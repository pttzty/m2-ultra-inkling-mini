#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "c_api.h"
#include "safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kHidden      = 2304;
constexpr uint32_t kNumLayers   = 24;
constexpr uint32_t kNumVisits   = 48;
constexpr uint32_t kNumHeads    = 24;
constexpr uint32_t kNumKvHeads  = 8;
constexpr uint32_t kHeadDim     = 128;
constexpr uint32_t kQDim        = 3072;
constexpr uint32_t kKvDim       = 1024;
constexpr uint32_t kRelExtent   = 1024;
constexpr uint32_t kSwaWindow   = 1024;
constexpr uint32_t kSwaCap      = 4096; // power-of-2 >= chunk(<=2048) + window(1024)
constexpr uint32_t kNumExperts  = 128;
constexpr uint32_t kTopK        = 8;
constexpr uint32_t kInterDim    = 1152;
constexpr uint32_t kGateRank    = 64;
constexpr uint32_t kVocabUnpad  = 200058;
constexpr float    kRmsEps      = 1e-6f;
constexpr float    kQkClip      = 22.627416997969522f;
constexpr float    kRelClip     = 8.0f;
constexpr float    kLogFloor    = 8192.0f;
constexpr float    kLogAlpha    = 0.1f;
constexpr float    kRouteScale  = 8.0f;
constexpr float    kFinalCap    = 30.0f;
constexpr float    kAttnScale   = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float    kDepthScale  = 1.0f / 48.0f;         // 1 / sqrt(2304)

inline bool is_full_layer(int lid) {
    return lid == 5 || lid == 11 || lid == 17 || lid == 23;
}
inline bool is_loop_layer(int lid) {
    return lid >= 6 && lid < 18;
}
inline bool is_mxfp8_layer(int lid) {
    return lid >= 20;
}
inline float bf16_to_f32_cpu(uint16_t u) {
    uint32_t bits = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline float bf16_round_f32_cpu(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

struct DepthAttnParams {
    uint32_t K, Q, D, block_stride_rows, block_start_idx;
    float scale;
};
struct GemmParams {
    uint32_t M, N, K, out_is_f32;
};
struct GemmSkParams {
    uint32_t M, N, K, out_is_f32, sk, k_stride;
};
struct KvSconvParams {
    uint32_t M, pos_start, kv_cap, is_ring, is_key;
    float threshold, eps;
};
struct QRelParams {
    uint32_t M, pos_start, is_full;
    float q_thresh, rel_thresh, log_floor, log_alpha;
};
struct AttnParams {
    uint32_t M, pos_start, kv_cap, is_ring, window, num_splits;
    float scale;
};
struct PostSconvParams {
    uint32_t M, D, add_residual_bf16, add_residual_f32, out_is_bf16;
};
struct MsgApplyPfParams {
    uint32_t M, D, x_stride_vecs, x_vec_idx, msg_vec_idx;
};
struct LmHeadParams {
    uint32_t V, K;
    float softcap;
    uint32_t write_logits;
};
struct SuperEntryParams {
    uint32_t K, Q, D, block_stride_rows, save_block;
    float scale, eps;
};
struct Qkv3Params {
    uint32_t N_q, N_kv, K;
};
struct SuperKvQRelParams {
    uint32_t pos, kv_cap, is_full, n_kv_stride;
    float qk_thresh, rel_thresh, log_floor, log_alpha, eps;
};
struct OProjSconvParams {
    uint32_t N, K, add_residual_bf16;
};
struct BatchParams {
    uint32_t M, qkv_stride;
};
struct DSparkCtxKvParams {
    uint32_t T, kv_offset, kv_cap, is_local;
    float eps;
};
struct DSparkAttnParams {
    uint32_t kv_len, kv_cap, is_local, window, num_splits;
    float scale;
};
struct DSparkMixParams {
    float a0, a1, a2, a3, eps;
};
struct DSparkScreenParams {
    uint32_t V, count, slice_len;
};

struct DSparkLayerWeights {
    bool is_local = false;
    id<MTLBuffer> dflare_norm = nil; // [2304] BF16
    id<MTLBuffer> in_norm     = nil; // [2304] BF16
    id<MTLBuffer> post_norm   = nil; // [2304] BF16
    id<MTLBuffer> q_norm      = nil; // [128] BF16
    id<MTLBuffer> k_norm      = nil; // [128] BF16
    id<MTLBuffer> k_norm_ctx  = nil; // [128] BF16
    id<MTLBuffer> w_qkv       = nil; // [5120, 2304] BF16 (Q@0, K@3072, V@4096)
    id<MTLBuffer> w_kv_ctx    = nil; // [2048, 2304] BF16 (K@0, V@1024)
    id<MTLBuffer> w_o         = nil; // [2304, 3072] BF16
    id<MTLBuffer> w_gate      = nil; // [9216, 2304] BF16
    id<MTLBuffer> w_up        = nil; // [9216, 2304] BF16
    id<MTLBuffer> w_down      = nil; // [2304, 9216] BF16
};

struct DSparkCache {
    bool is_local = false;
    uint32_t kv_cap = 0;
    uint32_t kv_pos = 0;
    id<MTLBuffer> k_cache = nil; // [8, kv_cap, 128] BF16
    id<MTLBuffer> v_cache = nil; // [8, kv_cap, 128] BF16
};

struct DFlash2GemmParams {
    uint32_t T, N, K;
};
struct DFlash2CtxKvParams {
    uint32_t T, kv_offset, kv_cap;
    float eps;
};
struct DFlash2AttnParams {
    uint32_t kv_len, kv_cap, window, num_splits;
    float scale;
};
struct DFlash2LmParams {
    uint32_t V, count, slice_len, num_slices;
};
struct DFlash2SelectParams {
    uint32_t count;
    float softcap;
};
struct DFlash2SampleSelectParams {
    uint32_t count;
    float softcap;
    float inv_temp;
    float top_p;
    uint32_t rng_lo;
    uint32_t rng_hi;
};
struct SampleLmParams {
    uint32_t V;
    uint32_t M;
    float softcap;
    float inv_temp;
    float prob_thresh;
    uint32_t _pad;
};
struct DFlash2EmbedParams {
    int32_t anchor_tok, mask_tok;
    uint32_t use_embed_norm;
    float eps;
};

struct DFlash2LayerWeights {
    id<MTLBuffer> in_norm        = nil; // [2304] BF16
    id<MTLBuffer> post_norm      = nil; // [2304] BF16
    id<MTLBuffer> q_norm         = nil; // [128] BF16
    id<MTLBuffer> k_norm         = nil; // [128] BF16
    id<MTLBuffer> attn_conv_base = nil; // [2, 2, 2304] BF16
    id<MTLBuffer> attn_conv_kp   = nil; // [144, 4, 2304] BF16 (pre-reordered by group!)
    id<MTLBuffer> mlp_conv_base  = nil; // [2, 2, 2304] BF16
    id<MTLBuffer> mlp_conv_kp    = nil; // [144, 4, 2304] BF16 (pre-reordered by group!)
    // Group-32 Symmetric Q8_0 weights (0.9994 cos, 7/7 exact token match, 1.88x faster!)
    id<MTLBuffer> w_qkv_q8 = nil, w_qkv_sc = nil;   // [6144, 2304] int8 + [6144, 72] half
    id<MTLBuffer> w_o_q8   = nil, w_o_sc   = nil;   // [2304, 4096] int8 + [2304, 128] half
    id<MTLBuffer> w_gate_q8= nil, w_gate_sc= nil;   // [6912, 2304] int8 + [6912, 72] half
    id<MTLBuffer> w_up_q8  = nil, w_up_sc  = nil;   // [6912, 2304] int8 + [6912, 72] half
    id<MTLBuffer> w_down_q8= nil, w_down_sc= nil;   // [2304, 6912] int8 + [2304, 216] half
};

struct DFlash2Cache {
    uint32_t kv_cap = 2048;
    uint32_t kv_pos = 0;
};

struct MessageGateWeights {
    id<MTLBuffer> down_w   = nil; // BF16 [64, 4608]
    id<MTLBuffer> forget_w = nil; // FP32 [2304, 64]
    id<MTLBuffer> gain_w   = nil; // FP32 [2304, 64]
};

struct LayerWeights {
    bool full = false;
    bool looped = false;
    bool mxfp8 = false;
    bool block_boundary = false;

    // Attention Residual queries (FP32)
    id<MTLBuffer> attn_res_q = nil; // [2304] or [3, 2304] (nil for layer 0)
    id<MTLBuffer> mlp_res_q  = nil; // [2304]

    // Norms (BF16 [2304])
    id<MTLBuffer> attn_norm   = nil; // sliding
    id<MTLBuffer> q_in_norm   = nil; // full
    id<MTLBuffer> k_in_norm   = nil; // full
    id<MTLBuffer> v_in_norm   = nil; // full
    id<MTLBuffer> mlp_norm    = nil;

    // Packed attention input projections (BF16)
    // Sliding: w_qkvrg_all = [wq(3072), wr(384), gate(3072), sink(24), wk(1024), wv(1024)] = [8600, 2304]
    // Full:    w_qkvrg_all = [wq(3072), wr(384), gate(3072), sink(24)] = [6552, 2304]
    //          w_k_all     = [wk(1024), k_sconv.weight_proj(32)] = [1056, 2304]
    //          w_v_all     = [wv(1024), v_sconv.weight_proj(32)] = [1056, 2304]
    id<MTLBuffer> w_qkvrg_all = nil;
    id<MTLBuffer> w_k_all     = nil;
    id<MTLBuffer> w_v_all     = nil;
    id<MTLBuffer> w_o         = nil; // [2304, 3072] BF16
    // P7b: Prefill-only pre-shifted (*128) FP16 mirrors (zero Decode touch, 16.5 TFLOP/s, 0-ULP!)
    id<MTLBuffer> w_qkvg_pf_f16 = nil; // [8192, 2304] FP16 (Q@0, Gate@3072, K@6144, V@7168)
    id<MTLBuffer> w_o_pf_f16    = nil; // [2304, 3072] FP16

    id<MTLBuffer> q_l2_scale   = nil; // [24, 128] BF16
    id<MTLBuffer> rel_l2_scale = nil; // [24, 16] BF16
    id<MTLBuffer> rel_proj     = nil; // [16, 1024] BF16

    // SConv weights (BF16)
    id<MTLBuffer> k_sconv_w    = nil; // Sliding: [1024, 4]; Full: static_w [4, 1024]
    id<MTLBuffer> v_sconv_w    = nil;
    id<MTLBuffer> attn_sconv_w = nil; // [2304, 4]
    id<MTLBuffer> mlp_sconv_w  = nil; // [2304, 4]

    // Loop controllers (for layers 6..17): 0=q, 1=k, 2=v, 3=mlp
    MessageGateWeights ctrl[4];
    // Sprint 2 E2b Load-time pre-packed controller weights (BF16)
    id<MTLBuffer> ctrl_qkv_down_w = nil; // [3, 64, 4608] BF16
    id<MTLBuffer> ctrl_qkv_fg_w   = nil; // [3, 2304, 128] BF16 ([0..63]=forget, [64..127]=gain)
    id<MTLBuffer> ctrl_mlp_fg_w   = nil; // [2304, 128] BF16

    // MoE Router (FP32)
    id<MTLBuffer> router_w    = nil; // [128, 2304] FP32
    id<MTLBuffer> router_bias = nil; // [128] FP32

    // MoE Experts
    id<MTLBuffer> w13_q  = nil;
    id<MTLBuffer> w13_s  = nil;
    id<MTLBuffer> w13_gs = nil; // NVFP4 only: [128] FP32
    id<MTLBuffer> w2_q   = nil;
    id<MTLBuffer> w2_s   = nil;
    id<MTLBuffer> w2_gs  = nil; // NVFP4 only: [128] FP32
};

struct VisitCache {
    bool is_full = false;
    uint32_t kv_cap = 0;
    id<MTLBuffer> k_cache = nil; // [8, kv_cap, 128] BF16
    id<MTLBuffer> v_cache = nil; // [8, kv_cap, 128] BF16
    id<MTLBuffer> conv_k    = nil; // [3, 1024] BF16
    id<MTLBuffer> conv_v    = nil; // [3, 1024] BF16
    id<MTLBuffer> conv_attn = nil; // [3, 2304] BF16
    id<MTLBuffer> conv_mlp  = nil; // [3, 2304] BF16
    // Per-token verify rollback history ([8, 3, C] BF16)
    id<MTLBuffer> conv_k_hist    = nil;
    id<MTLBuffer> conv_v_hist    = nil;
    id<MTLBuffer> conv_attn_hist = nil;
    id<MTLBuffer> conv_mlp_hist  = nil;
};

} // namespace

struct InklingPrefixHandle {
    uint32_t prefix_len = 0;
    // Snapshot of the 40 SWA ring buffers (only last min(prefix_len, 1024) or full 2048 ring) + all 48x4 conv states!
    // Global layers (8 visits) live untouched in engine KV buffers at [0, prefix_len)!
    struct SwaSnap {
        int visit_idx;
        id<MTLBuffer> k_buf;
        id<MTLBuffer> v_buf;
    };
    std::vector<SwaSnap> swa_snaps;
    struct ConvSnap {
        id<MTLBuffer> ck, cv, ca, cm;
    };
    std::vector<ConvSnap> conv_snaps;
    // Also backup Global KV prefixes in case prefix cache is reused across different prefixes
    struct GlobalSnap {
        int visit_idx;
        uint32_t len;
        id<MTLBuffer> k_buf;
        id<MTLBuffer> v_buf;
    };
    std::vector<GlobalSnap> global_snaps;
    bool global_in_place_valid = true;
    // DSpark MTP prefix snapshot (only 32 MB for SWA L0/L2 + 18 KB last_hidden!)
    bool has_mtp = false;
    bool has_dflash2 = false;
    uint32_t draft_kv_pos[3] = {0, 0, 0};
    id<MTLBuffer> draft_swa_k[2] = {nil, nil}; // layers 0 and 2
    id<MTLBuffer> draft_swa_v[2] = {nil, nil};
    id<MTLBuffer> draft_last_hidden = nil;     // [4, 2304] BF16
    // DFlash2 prefix snapshot (2 contiguous 20 MB buffers = 40 MB total, 0 global KV!)
    uint32_t df2_kv_pos = 0;
    id<MTLBuffer> df2_swa_k_all = nil;
    id<MTLBuffer> df2_swa_v_all = nil;
};

struct InklingEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Pipelines
    id<MTLComputePipelineState> pso_embed_rmsnorm = nil;
    id<MTLComputePipelineState> pso_unweighted_bf16_f32 = nil;
    id<MTLComputePipelineState> pso_unweighted_f32_f32 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_f32_bf16 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_bf16_bf16 = nil;
    id<MTLComputePipelineState> pso_depth_attn = nil;
    id<MTLComputePipelineState> pso_msg_prep = nil;
    id<MTLComputePipelineState> pso_msg_apply = nil;
    id<MTLComputePipelineState> pso_msg_apply_fast = nil;
    id<MTLComputePipelineState> pso_copy_u32 = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_m1 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_small = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_kv_sconv_static = nil;
    id<MTLComputePipelineState> pso_kv_sconv_dynamic = nil;
    id<MTLComputePipelineState> pso_q_rel_prep = nil;
    id<MTLComputePipelineState> pso_q_rel_clip_pf = nil;
    id<MTLComputePipelineState> pso_rel_proj_mma_pf = nil;
    id<MTLComputePipelineState> pso_attn_decode = nil;
    id<MTLComputePipelineState> pso_attn_split_reduce = nil;
    id<MTLComputePipelineState> pso_attn_prefill = nil;
    id<MTLComputePipelineState> pso_attn_prefill_gqa3 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_far_1h = nil;
    id<MTLComputePipelineState> pso_attn_prefill_near_gqa3 = nil;
    id<MTLComputePipelineState> pso_post_sconv = nil;
    id<MTLComputePipelineState> pso_moe_router = nil;
    id<MTLComputePipelineState> pso_moe_router_logits = nil;
    id<MTLComputePipelineState> pso_moe_router_select = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4 = nil;
    id<MTLComputePipelineState> pso_moe_w2_nvfp4 = nil;
    id<MTLComputePipelineState> pso_moe_w13_mxfp8 = nil;
    id<MTLComputePipelineState> pso_moe_w2_mxfp8 = nil;
    id<MTLComputePipelineState> pso_lm_head_m1 = nil;
    id<MTLComputePipelineState> pso_argmax_final = nil;
    id<MTLComputePipelineState> pso_extract_bf16 = nil;
    id<MTLComputePipelineState> pso_super_attn_entry = nil;
    id<MTLComputePipelineState> pso_super_mlp_entry = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_qkv_3in = nil;
    id<MTLComputePipelineState> pso_super_kv_q_rel = nil;
    id<MTLComputePipelineState> pso_o_proj_post_sconv = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_top8 = nil;
    id<MTLComputePipelineState> pso_moe_w13_mxfp8_top8 = nil;
    id<MTLComputePipelineState> pso_moe_w2_nvfp4_sconv = nil;
    id<MTLComputePipelineState> pso_moe_w2_mxfp8_sconv = nil;
    // Sprint 2 E2b pipelines
    id<MTLComputePipelineState> pso_super_msg_attn_entry = nil;
    id<MTLComputePipelineState> pso_batched_msg_down_3x = nil;
    id<MTLComputePipelineState> pso_batched_msg_apply_3x = nil;
    id<MTLComputePipelineState> pso_bf16_gemv_qkv_3in_normed = nil;
    id<MTLComputePipelineState> pso_super_mlp_entry_msg = nil;
    id<MTLComputePipelineState> pso_msg_down_1x = nil;
    id<MTLComputePipelineState> pso_msg_apply_1x = nil;
    id<MTLComputePipelineState> pso_moe_router_from_y = nil;
    id<MTLComputePipelineState> pso_moe_router_wide = nil;
    id<MTLComputePipelineState> pso_loop_pass_reset = nil;
    id<MTLComputePipelineState> pso_attn_decode_fast = nil;
    id<MTLComputePipelineState> pso_attn_decode_gqa3 = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_top8_v2 = nil;
    // Sprint 3 E3a pipelines
    id<MTLComputePipelineState> pso_moe_w2_nvfp4_fast_sconv = nil;
    id<MTLComputePipelineState> pso_moe_w2_mxfp8_fast_sconv = nil;
    id<MTLComputePipelineState> pso_o_proj_post_sconv_wide = nil;
    // Sprint 3 E3b pipelines
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_2304 = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_1152_u4 = nil;
    id<MTLComputePipelineState> pso_moe_w13_mxfp8_prescored = nil;
    id<MTLComputePipelineState> pso_super_attn_entry_288 = nil;
    id<MTLComputePipelineState> pso_super_mlp_entry_288 = nil;
    // Sprint 3 E3c pipelines
    id<MTLComputePipelineState> pso_super_msg_attn_entry_288 = nil;
    id<MTLComputePipelineState> pso_super_mlp_entry_msg_288 = nil;
    id<MTLComputePipelineState> pso_moe_w2_nvfp4_u4_sconv = nil;
    // Sprint 4A: 0-ULP Batch Verify (M <= 8) + Deduplicated MoE pipelines
    id<MTLComputePipelineState> pso_capture_mtp_hidden = nil;
    id<MTLComputePipelineState> pso_super_attn_entry_288_b = nil;
    id<MTLComputePipelineState> pso_super_mlp_entry_288_b = nil;
    id<MTLComputePipelineState> pso_super_msg_attn_entry_288_b = nil;
    id<MTLComputePipelineState> pso_super_mlp_entry_msg_288_b = nil;
    id<MTLComputePipelineState> pso_loop_pass_reset_288_b = nil;
    id<MTLComputePipelineState> pso_batched_msg_down_3x_b[9] = {};
    id<MTLComputePipelineState> pso_batched_msg_apply_3x_b[9] = {};
    id<MTLComputePipelineState> pso_batched_rmsnorm_3x_ss_b = nil;
    id<MTLComputePipelineState> pso_msg_down_1x_b[9] = {};
    id<MTLComputePipelineState> pso_msg_apply_1x_b[9] = {};
    id<MTLComputePipelineState> pso_rmsnorm_1x_ss_b = nil;
    id<MTLComputePipelineState> pso_qkv_single_b[9] = {};
    id<MTLComputePipelineState> pso_qkv_3in_b[9] = {};
    id<MTLComputePipelineState> pso_super_kv_q_rel_b = nil;
    id<MTLComputePipelineState> pso_attn_decode_fast_strided = nil;
    id<MTLComputePipelineState> pso_attn_reduce_strided = nil;
    id<MTLComputePipelineState> pso_o_proj_post_sconv_b[9] = {};
    id<MTLComputePipelineState> pso_moe_router_wide_b[9] = {};
    id<MTLComputePipelineState> pso_moe_select_dedup_b = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_q1 = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_q2 = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_q3 = nil;
    id<MTLComputePipelineState> pso_moe_w13_nvfp4_q4 = nil;
    id<MTLComputePipelineState> pso_moe_w2_nvfp4_q1 = nil;
    id<MTLComputePipelineState> pso_moe_w2_nvfp4_q2 = nil;
    id<MTLComputePipelineState> pso_moe_w2_nvfp4_q3 = nil;
    id<MTLComputePipelineState> pso_moe_w2_nvfp4_q4 = nil;
    id<MTLComputePipelineState> pso_moe_w13_mxfp8_q1 = nil;
    id<MTLComputePipelineState> pso_moe_w13_mxfp8_q2 = nil;
    id<MTLComputePipelineState> pso_moe_w13_mxfp8_q3 = nil;
    id<MTLComputePipelineState> pso_moe_w13_mxfp8_q4 = nil;
    id<MTLComputePipelineState> pso_moe_w2_mxfp8_q1 = nil;
    id<MTLComputePipelineState> pso_moe_w2_mxfp8_q2 = nil;
    id<MTLComputePipelineState> pso_moe_w2_mxfp8_q3 = nil;
    id<MTLComputePipelineState> pso_moe_w2_mxfp8_q4 = nil;
    id<MTLComputePipelineState> pso_post_mlp_sconv_reduce_b = nil;
    id<MTLComputePipelineState> pso_lm_head_argmax_b[9] = {};
    id<MTLComputePipelineState> pso_argmax_final_b = nil;
    id<MTLComputePipelineState> pso_target_prep_f16 = nil;
    id<MTLComputePipelineState> pso_target_lm_top2_b[9] = {};
    id<MTLComputePipelineState> pso_target_lm_exact_argmax = nil;
    // Sprint 4B: Native Metal DSpark MTP Drafter pipelines
    id<MTLComputePipelineState> pso_dspark_fold_w = nil;
    id<MTLComputePipelineState> pso_dspark_fold_b = nil;
    id<MTLComputePipelineState> pso_dspark_mix_norm = nil;
    id<MTLComputePipelineState> pso_dspark_ctx_kv_small = nil;
    id<MTLComputePipelineState> pso_dspark_ctx_knorm_rope = nil;
    id<MTLComputePipelineState> pso_dspark_embed_block8 = nil;
    id<MTLComputePipelineState> pso_dspark_add_rmsnorm8 = nil;
    id<MTLComputePipelineState> pso_dspark_gemm8 = nil;
    id<MTLComputePipelineState> pso_dspark_mlp_swiglu8 = nil;
    id<MTLComputePipelineState> pso_dspark_qk_rope8 = nil;
    id<MTLComputePipelineState> pso_dspark_attn_bidir8 = nil;
    id<MTLComputePipelineState> pso_dspark_attn_reduce8 = nil;
    id<MTLComputePipelineState> pso_dspark_prep_f16 = nil;
    id<MTLComputePipelineState> pso_dspark_lm_q4_screen[8] = {};
    id<MTLComputePipelineState> pso_dspark_markov_ctx = nil;
    id<MTLComputePipelineState> pso_dspark_markov_gru = nil;
    id<MTLComputePipelineState> pso_dspark_markov_score = nil;
    id<MTLComputePipelineState> pso_dspark_markov_pick = nil;
    id<MTLComputePipelineState> pso_dspark_markov_pick_gru = nil;
    // DFlash 2 Native Metal Drafter pipelines
    id<MTLComputePipelineState> pso_df2_gemm_t8 = nil;
    id<MTLComputePipelineState> pso_df2_gemm_t8_q8 = nil;
    id<MTLComputePipelineState> pso_df2_gemm_pf_q8 = nil;
    id<MTLComputePipelineState> pso_df2_rmsnorm = nil;
    id<MTLComputePipelineState> pso_df2_ctx_knorm_rope_all5 = nil;
    id<MTLComputePipelineState> pso_df2_embed_in_norm8 = nil;
    id<MTLComputePipelineState> pso_df2_fused_conv_kp_pre = nil;
    id<MTLComputePipelineState> pso_df2_dyn_conv_post_add_norm = nil;
    id<MTLComputePipelineState> pso_df2_qk_rope8 = nil;
    id<MTLComputePipelineState> pso_df2_attn_mma8 = nil;
    id<MTLComputePipelineState> pso_df2_attn_reduce8 = nil;
    id<MTLComputePipelineState> pso_df2_mlp_swiglu_q8 = nil;
    id<MTLComputePipelineState> pso_df2_lm_bf16_top16 = nil;
    id<MTLComputePipelineState> pso_df2_top16_reduce = nil;
    id<MTLComputePipelineState> pso_df2_lm_q4_top4 = nil;
    id<MTLComputePipelineState> pso_df2_top32_rescore = nil;
    id<MTLComputePipelineState> pso_df2_select = nil;
    id<MTLComputePipelineState> pso_df2_select_sample = nil;
    id<MTLComputePipelineState> pso_target_lm_logits_b = nil;
    id<MTLComputePipelineState> pso_target_logits_row_stats = nil;
    id<MTLComputePipelineState> pso_target_logits_collect = nil;

    // Sprint 5A + P6a + P7c-3: 4-Queue (BM64/BM32/BM16/BM8) FP16-MMA Prefill MoE PSOs
    id<MTLComputePipelineState> pso_bf16_to_f16_vec8 = nil;
    id<MTLComputePipelineState> pso_bf16_to_f16_vec8_s128 = nil;
    id<MTLComputePipelineState> pso_f16_gemm_qkv_scatter_64x64 = nil;
    id<MTLComputePipelineState> pso_f16_gemm_qkv_scatter_64x64_pk = nil;
    id<MTLComputePipelineState> pso_f16_gemm_o_pk_64x64 = nil;
    id<MTLComputePipelineState> pso_f16_gemm_o_pk_32x64 = nil;
    id<MTLComputePipelineState> pso_pack_f16_row_64x32 = nil;
    id<MTLComputePipelineState> pso_f16_gemm_pf_64x64 = nil;
    id<MTLComputePipelineState> pso_f16_gemm_pf_32x64 = nil;
    id<MTLComputePipelineState> pso_moe_pf_sort_tiles = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_nvfp4_bm64 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_nvfp4 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_nvfp4_bm16 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_nvfp4_bm8 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_nvfp4_bm64 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_nvfp4 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_nvfp4_bm16 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_nvfp4_bm8 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_mxfp8_bm64 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_mxfp8 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_mxfp8_bm16 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w13_mxfp8_bm8 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_mxfp8_bm64 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_mxfp8 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_mxfp8_bm16 = nil;
    id<MTLComputePipelineState> pso_moe_pf_w2_mxfp8_bm8 = nil;
    id<MTLComputePipelineState> pso_moe_pf_reduce = nil;
    id<MTLBuffer> buf_lut_nvfp4_c13 = nil;      // [256] half4 (2 KB, 0-ULP BF16 sc1/sc3 FMA!)
    id<MTLBuffer> buf_lut_e4m3_f32 = nil;       // [256] float (1 KB, exact E4M3FN*2^-8 LUT!)
    id<MTLBuffer> buf_lut_ue8m0_p8_h = nil;     // [256] half  (512 B)
    id<MTLBuffer> buf_mlp_norm_f16 = nil;       // [max_chunk, 2304] FP16
    // Sprint 5B/5C + P6b: 0-ULP Shifted FP16-MMA Prefill Dense GEMMs & MessageGate
    id<MTLComputePipelineState> pso_bf16_gemm_qkv_scatter_64x64 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_pf_64x64_f16 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_pf_h16 = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_pf_h16_sk = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_sk_reduce = nil;
    id<MTLComputePipelineState> pso_bf16_gemm_pf_16x32 = nil;
    id<MTLComputePipelineState> pso_msg_apply_pf_h16 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_f32_bf16_reg576 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_f32_bf16_3x_reg576 = nil;
    id<MTLComputePipelineState> pso_unweighted_bf16_f32_reg576 = nil;
    id<MTLComputePipelineState> pso_unweighted_f32_f32_reg576 = nil;
    id<MTLComputePipelineState> pso_attn_lid0_entry_pf_576 = nil;
    id<MTLComputePipelineState> pso_msg_prep_3x_pf_576 = nil;
    id<MTLComputePipelineState> pso_msg_prep_1x_pf_576 = nil;
    id<MTLComputePipelineState> pso_loop_pass_reset_pf_576 = nil;
    id<MTLComputePipelineState> pso_depth_attn_pf_q1[5] = {}; // K = 1..4
    id<MTLComputePipelineState> pso_depth_attn_pf_q3[5] = {}; // K = 1..4
    id<MTLComputePipelineState> pso_depth_attn_pf_q4k1 = nil;
    id<MTLComputePipelineState> pso_post_sconv_par = nil;
    id<MTLComputePipelineState> pso_post_sconv_moe_reduce_par = nil;
    id<MTLComputePipelineState> pso_kv_sconv_static_par = nil;
    id<MTLComputePipelineState> pso_kv_sconv_dynamic_par = nil;
    id<MTLComputePipelineState> pso_sconv_tail3 = nil;
    id<MTLBuffer> buf_pf_sorted_slots = nil;    // [max_chunk * 8] uint32
    id<MTLBuffer> buf_pf_tile_desc = nil;       // [512] uint4
    id<MTLBuffer> buf_pf_ind_args = nil;        // [4] uint32
    id<MTLBuffer> buf_splitk_partial = nil;     // [max_chunk * 2048] FP32
    size_t        buf_splitk_elems = 0;

    // Sprint 4B: DSpark / DFlash2 Drafter Weights, Caches & Scratch Buffers
    bool has_mtp = false;
    bool use_dflash2 = false;
    uint32_t df2_use_embed_norm = 1;
    bool df2_use_q4_lm = true;
    uint32_t df2_attn_ns = 0; // 0 = auto optimal MMA split count (1/4/8/12)
    int32_t mtp_k = 7; // default max draft depth k (1..7); >0: adaptive L*, <0: fixed L = -k
    // DFlash2 Weights, Caches & Scratch
    DFlash2LayerWeights df2_layers[5];
    DFlash2Cache        df2_caches[5];
    id<MTLBuffer> df2_k_cache_all = nil; // [5, 8, 2048, 128] BF16 (20 MB contiguous!)
    id<MTLBuffer> df2_v_cache_all = nil; // [5, 8, 2048, 128] BF16 (20 MB contiguous!)
    id<MTLBuffer> df2_k_norm_all  = nil; // [5, 128] BF16
    id<MTLBuffer> df2_fc_q8 = nil, df2_fc_sc = nil;         // [2304, 9216] Q8_0
    id<MTLBuffer> df2_all_kv_q8 = nil, df2_all_kv_sc = nil; // [10240, 2304] Q8_0 (all 5 layers batched!)
    id<MTLBuffer> df2_hidden_norm = nil; // [2304] BF16
    id<MTLBuffer> df2_norm        = nil; // [2304] BF16
    id<MTLBuffer> df2_sel_hproj   = nil; // [256, 2304] BF16
    id<MTLBuffer> df2_sel_pred_cb = nil; // [201024, 256] BF16
    id<MTLBuffer> df2_sel_succ_cb = nil; // [201024, 256] BF16
    id<MTLBuffer> buf_df2_ctx_raw  = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_df2_ctx      = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_df2_kv_raw   = nil; // [max_chunk, 10240] BF16 (all 5 layers!)
    id<MTLBuffer> buf_df2_res      = nil; // [8, 2304] BF16
    id<MTLBuffer> buf_df2_norm     = nil; // [8, 2304] BF16
    id<MTLBuffer> buf_df2_conv     = nil; // [8, 2304] BF16
    id<MTLBuffer> buf_df2_sub_out  = nil; // [8, 2304] BF16
    id<MTLBuffer> buf_df2_dyn      = nil; // [8, 576] BF16
    id<MTLBuffer> buf_df2_qkv      = nil; // [8, 6144] BF16
    id<MTLBuffer> buf_df2_q        = nil; // [8, 32, 128] BF16
    id<MTLBuffer> buf_df2_k        = nil; // [8, 8, 128] BF16
    id<MTLBuffer> buf_df2_attn_out = nil; // [8, 4096] BF16
    id<MTLBuffer> buf_df2_part_out = nil; // [8, 32, 2, 128] FP32
    id<MTLBuffer> buf_df2_part_ml  = nil; // [8, 32, 2, 2] FP32
    id<MTLBuffer> buf_df2_mlp_act  = nil; // [8, 6912] BF16
    id<MTLBuffer> buf_df2_x_f16    = nil; // [2304, 8] FP16
    id<MTLBuffer> buf_df2_cand_v   = nil; // [7, 1001 * 16] FP32
    id<MTLBuffer> buf_df2_cand_i   = nil; // [7, 1001 * 16] int32
    id<MTLBuffer> buf_df2_top16_v  = nil; // [7, 16] FP32
    id<MTLBuffer> buf_df2_top16_i  = nil; // [7, 16] int32
    id<MTLBuffer> buf_df2_h_proj   = nil; // [8, 256] BF16
    id<MTLBuffer> buf_df2_toks     = nil; // [8] int32
    id<MTLBuffer> buf_df2_conf     = nil; // [8] FP32
    id<MTLBuffer> buf_df2_q_ids    = nil; // [7, 16] int32 (lazy, stochastic sampling)
    id<MTLBuffer> buf_df2_q_probs  = nil; // [7, 16] FP32  (lazy, stochastic sampling)
    id<MTLBuffer> buf_sample_logits    = nil; // [8, V] FP32 (lazy, ~6.4 MB)
    id<MTLBuffer> buf_sample_part_ml   = nil; // [8, 1001] float2
    id<MTLBuffer> buf_sample_row_stats = nil; // [8] float2
    id<MTLBuffer> buf_sample_cand_cnt  = nil; // [8] uint32
    id<MTLBuffer> buf_sample_cand_tok  = nil; // [8, 2048] int32
    id<MTLBuffer> buf_sample_cand_prob = nil; // [8, 2048] FP32
    float dspark_alpha[4][4] = {};
    DSparkLayerWeights dspark_layers[3];
    DSparkCache dspark_caches[3];
    id<MTLBuffer> dspark_mask_embed = nil;      // [2304] BF16
    id<MTLBuffer> dspark_norm = nil;            // [2304] BF16
    id<MTLBuffer> dspark_markov_dflare = nil;   // [2304] BF16
    id<MTLBuffer> dspark_markov_w1 = nil;       // [201024, 256] BF16
    id<MTLBuffer> dspark_rnn_proj_w = nil;      // [768, 5120] BF16
    id<MTLBuffer> dspark_rnn_proj_b = nil;      // [768] BF16
    id<MTLBuffer> dspark_fold_w = nil;          // [200058, 256] BF16
    id<MTLBuffer> dspark_fold_b = nil;          // [200058] FP32
    id<MTLBuffer> dspark_lm_q4 = nil;           // [200058, 72] uint4 (affine Q4 draft-only head)
    id<MTLBuffer> dspark_lm_sb = nil;           // [200058, 72] half2(scale, bias)
    // DSpark scratch buffers
    id<MTLBuffer> buf_mtp_last_hidden = nil;    // [4, 2304] BF16
    id<MTLBuffer> buf_dspark_ctx = nil;         // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_dspark_kv_raw = nil;      // [max_chunk, 2048] BF16
    id<MTLBuffer> buf_dspark_x = nil;           // [8, 2304] BF16
    id<MTLBuffer> buf_dspark_res = nil;         // [8, 2304] BF16
    id<MTLBuffer> buf_dspark_norm = nil;        // [8, 2304] BF16
    id<MTLBuffer> buf_dspark_qkv = nil;         // [8, 5120] BF16
    id<MTLBuffer> buf_dspark_q = nil;           // [8, 24, 128] BF16
    id<MTLBuffer> buf_dspark_k = nil;           // [8, 8, 128] BF16
    id<MTLBuffer> buf_dspark_attn_out = nil;    // [8, 3072] BF16
    id<MTLBuffer> buf_dspark_mlp_act = nil;     // [8, 9216] BF16
    id<MTLBuffer> buf_dspark_f_rnn = nil;       // [2304] BF16
    id<MTLBuffer> buf_dspark_cand_v = nil;      // [7, 4096] BF16
    id<MTLBuffer> buf_dspark_cand_i = nil;      // [7, 4096] int32
    id<MTLBuffer> buf_dspark_ctx_rnn = nil;     // [7, 768] FP32
    id<MTLBuffer> buf_dspark_state = nil;       // [256] BF16
    id<MTLBuffer> buf_dspark_latent = nil;      // [256] BF16
    id<MTLBuffer> buf_dspark_part_v = nil;      // [128] FP32
    id<MTLBuffer> buf_dspark_part_t = nil;      // [128] int32
    id<MTLBuffer> buf_dspark_part_s = nil;      // [128] FP32
    id<MTLBuffer> buf_dspark_toks = nil;        // [8] int32 (slot 0=anchor, 1..7=drafts)
    id<MTLBuffer> buf_dspark_conf = nil;        // [8] FP32 (softmax max prob per drafted token!)
    id<MTLBuffer> buf_dspark_x_f16 = nil;       // [7, 2304] FP16
    id<MTLBuffer> buf_dspark_x_sum = nil;       // [7, 72] FP32
    // Split cnt==1 vs cnt==2 vs cnt>=3 dedup + pre-expanded FP16 MoE activation buffers
    id<MTLBuffer> buf_u1_e = nil;               // [128] int32 (0..63: q1_e, 64..127: q2_e)
    id<MTLBuffer> buf_u1_slot = nil;            // [192] uint32 (0..63: q1_slot, 64..191: q2_slots[64,2])
    id<MTLBuffer> buf_mlp_norm_f32 = nil;       // [8, 2304] FP32
    id<MTLBuffer> buf_moe_act_f32 = nil;        // [8, 8, 1152] FP32
    id<MTLBuffer> buf_lm_x_f16 = nil;           // [2304, 8] FP16 (for V2 simdgroup_half8x8 LM head!)

    // Global weights
    id<MTLBuffer> w_embed      = nil; // [201024, 2304] BF16
    id<MTLBuffer> w_embed_norm = nil; // [2304] BF16
    id<MTLBuffer> w_final_norm = nil; // [2304] BF16
    id<MTLBuffer> w_unembed    = nil; // [200058, 2304] BF16
    id<MTLBuffer> w_out_query  = nil; // [2304] FP32
    id<MTLBuffer> w_msg_q[12]  = {};  // [4, 2304] FP32 per looped layer
    LayerWeights layers[kNumLayers];

    // KV & Conv Caches (48 logical visits)
    VisitCache caches[kNumVisits];
    uint32_t max_seq_len = 40960;
    uint32_t max_chunk = 512;
    uint32_t seq_pos = 0;

    // Scratch Activation Buffers (allocated once for max_chunk!)
    id<MTLBuffer> buf_tokens          = nil; // [max_chunk] int32
    id<MTLBuffer> buf_h               = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_prelude_h       = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_normed_res      = nil; // [max_chunk, 2304] FP32
    id<MTLBuffer> buf_block_states    = nil; // [4, max_chunk, 2304] FP32
    id<MTLBuffer> buf_msg_bank_block  = nil; // [1, max_chunk, 2304] FP32
    id<MTLBuffer> buf_msg_bank_part   = nil; // [max_chunk, 2304] FP32
    id<MTLBuffer> buf_messages        = nil; // [max_chunk, 4, 2304] FP32
    id<MTLBuffer> buf_attn_in         = nil; // [max_chunk, 3, 2304] FP32
    id<MTLBuffer> buf_q_norm          = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_k_norm          = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_v_norm          = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_msg_cat         = nil; // [max_chunk, 4608] BF16
    id<MTLBuffer> buf_msg_z           = nil; // [max_chunk, 64] FP32
    id<MTLBuffer> buf_msg_y           = nil; // [max_chunk, 2304] FP32
    id<MTLBuffer> buf_msg_cat_3x      = nil; // [3, 4608] BF16
    id<MTLBuffer> buf_msg_z_3x        = nil; // [3, 64] BF16
    id<MTLBuffer> buf_msg_y_3x        = nil; // [3, 2304] FP32
    id<MTLBuffer> buf_msg_part_ss     = nil; // [3, 36] FP32
    id<MTLBuffer> buf_router_logits   = nil; // [max_chunk, 128] FP32
    id<MTLBuffer> buf_qkvrg_out       = nil; // [max_chunk, 8600] BF16
    id<MTLBuffer> buf_k_all_out       = nil; // [max_chunk, 1056] BF16
    id<MTLBuffer> buf_v_all_out       = nil; // [max_chunk, 1056] BF16
    id<MTLBuffer> buf_q_raw           = nil; // [max_chunk, 3072] BF16 (used when M>1)
    id<MTLBuffer> buf_r_raw           = nil; // [max_chunk, 384] BF16
    id<MTLBuffer> buf_gate            = nil; // [max_chunk, 3072] BF16
    id<MTLBuffer> buf_sinks           = nil; // [max_chunk, 24] BF16
    id<MTLBuffer> buf_k_raw           = nil; // [max_chunk, 1024] BF16
    id<MTLBuffer> buf_v_raw           = nil; // [max_chunk, 1024] BF16
    id<MTLBuffer> buf_k_dyn           = nil; // [max_chunk, 32] BF16
    id<MTLBuffer> buf_v_dyn           = nil; // [max_chunk, 32] BF16
    id<MTLBuffer> buf_q_ready         = nil; // [max_chunk, 3072] BF16
    id<MTLBuffer> buf_rel_bias        = nil; // [max_chunk, 24, 1024] BF16
    id<MTLBuffer> buf_attn_out        = nil; // [max_chunk, 3072] BF16
    id<MTLBuffer> buf_split_out       = nil; // [8, 24, 32, 128] FP32 (for split-KV decode)
    id<MTLBuffer> buf_split_ml        = nil; // [8, 24, 32, 2] FP32
    id<MTLBuffer> buf_o_out           = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_res_f32         = nil; // [max_chunk, 2304] FP32
    id<MTLBuffer> buf_mlp_in          = nil; // [max_chunk, 2304] FP32
    id<MTLBuffer> buf_mlp_norm        = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_top_idx         = nil; // [max_chunk, 8] int32
    id<MTLBuffer> buf_top_w           = nil; // [max_chunk, 8] FP32
    id<MTLBuffer> buf_moe_act         = nil; // [max_chunk, 8, 1152] BF16
    id<MTLBuffer> buf_moe_out         = nil; // [max_chunk, 2304] BF16
    id<MTLBuffer> buf_logits          = nil; // [200058] FP32
    id<MTLBuffer> buf_part_val        = nil; // [16384] FP32
    id<MTLBuffer> buf_part_idx        = nil; // [16384] int32
    id<MTLBuffer> buf_out_tok         = nil; // [16] int32
    // Sprint 4A: Batch MoE dedup + MTP hidden state capture scratch
    id<MTLBuffer> buf_unique_e        = nil; // [64] int32
    id<MTLBuffer> buf_exp_count       = nil; // [64] uint32
    id<MTLBuffer> buf_exp_slots       = nil; // [64, 8] uint32
    id<MTLBuffer> buf_num_unique      = nil; // [1] uint32
    id<MTLBuffer> buf_moe_partial     = nil; // [8, 8, 2304] FP32
    id<MTLBuffer> buf_mtp_hidden      = nil; // [max_chunk, 4, 2304] BF16

    // Memory tracking
    size_t allocated_bytes = 0;
    size_t peak_bytes = 0;
    InklingPrefixHandle* last_prefix_owner = nullptr;
    id<MTLResidencySet> weight_residency_set = nil;

    ~InklingEngine() {
        if (@available(macOS 15.0, *)) {
            if (weight_residency_set) {
                if (queue) [queue removeResidencySet:weight_residency_set];
                [weight_residency_set endResidency];
                weight_residency_set = nil;
            }
        }
    }

    id<MTLBuffer> make_buf(size_t nbytes, const void* init_data = nullptr, bool zero_if_null = true) {
        size_t aligned = std::max<size_t>(256, (nbytes + 255) & ~size_t(255));
        id<MTLBuffer> b = [dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal newBufferWithLength failed");
        if (init_data && nbytes > 0) {
            std::memcpy(b.contents, init_data, nbytes);
        } else if (zero_if_null && nbytes > 0) {
            std::memset(b.contents, 0, nbytes);
        }
        allocated_bytes += aligned;
        peak_bytes = std::max(peak_bytes, allocated_bytes);
        return b;
    }

    id<MTLBuffer> make_buf_bf16_to_f32(const uint8_t* src, size_t num_elems) {
        id<MTLBuffer> b = make_buf(num_elems * sizeof(float));
        float* dst = static_cast<float*>(b.contents);
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < num_elems; ++i) {
            dst[i] = bf16_to_f32_cpu(s16[i]);
        }
        return b;
    }

    id<MTLComputePipelineState> make_pso(NSString* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            throw std::runtime_error(std::string("Missing Metal kernel: ") + name.UTF8String);
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("PSO error for ") + name.UTF8String + ": " + err.localizedDescription.UTF8String);
        }
        return pso;
    }

    void init_metal(const std::string& shader_path) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("No Metal device available");
        queue = [dev newCommandQueue];

        std::ifstream ifs(shader_path);
        if (!ifs) throw std::runtime_error("Cannot open Metal shader: " + shader_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        // Append modular Metal shaders (batch verify, DSpark, DFlash 2, prefill MoE)
        std::string shader_dir = shader_path.substr(0, shader_path.find_last_of('/') + 1);
        for (const char* extra : {"batch_mtp.metal", "dspark.metal", "dflash2.metal", "prefill_moe.metal"}) {
            std::string ep = shader_dir + extra;
            std::ifstream ifs_e(ep);
            if (!ifs_e) throw std::runtime_error("Cannot open Metal shader: " + ep);
            ss << "\n" << ifs_e.rdbuf();
        }
        std::string src_str = ss.str();

        NSError* err = nil;
        NSString* ns_src = [NSString stringWithUTF8String:src_str.c_str()];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast; // Matches MLX mx.fast.metal_kernel + peak decode/verify throughput
        lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        if (!lib) {
            throw std::runtime_error(std::string("Metal shader compile error:\n") + err.localizedDescription.UTF8String);
        }
        MTLCompileOptions* opts_safe = [MTLCompileOptions new];
        opts_safe.mathMode = MTLMathModeSafe; // Matches MLX built-in metallib (-fno-fast-math)
        id<MTLLibrary> lib_safe = [dev newLibraryWithSource:ns_src options:opts_safe error:&err];
        if (!lib_safe) {
            throw std::runtime_error(std::string("Metal safe shader compile error:\n") + err.localizedDescription.UTF8String);
        }
        auto make_pso_safe = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib_safe newFunctionWithName:name];
            if (!fn) throw std::runtime_error(std::string("Metal safe fn not found: ") + name.UTF8String);
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) throw std::runtime_error(std::string("Safe PSO error: ") + name.UTF8String);
            return pso;
        };

        pso_embed_rmsnorm       = make_pso_safe(@"embed_rmsnorm");
        pso_unweighted_bf16_f32 = make_pso_safe(@"unweighted_rmsnorm_bf16_to_f32");
        pso_unweighted_f32_f32  = make_pso_safe(@"unweighted_rmsnorm_f32_to_f32");
        pso_rmsnorm_f32_bf16    = make_pso_safe(@"rmsnorm_f32_to_bf16");
        pso_rmsnorm_bf16_bf16   = make_pso_safe(@"rmsnorm_bf16_to_bf16");
        pso_depth_attn          = make_pso_safe(@"depth_attention_kernel");
        pso_msg_prep            = make_pso_safe(@"msg_gate_prep_cat");
        pso_msg_apply           = make_pso_safe(@"msg_gate_apply_rmsnorm");
        pso_msg_apply_fast      = make_pso_safe(@"msg_gate_apply_bf16_fast");
        pso_copy_u32            = make_pso(@"copy_u32_kernel");
        pso_bf16_gemv_m1        = make_pso(@"bf16_gemv_m1");
        pso_bf16_gemm_small     = make_pso(@"bf16_gemm_small_m");
        pso_bf16_gemm_tiled     = make_pso(@"bf16_gemm_tiled");
        pso_kv_sconv_static     = make_pso_safe(@"fused_kv_sconv_static_cache");
        pso_kv_sconv_dynamic    = make_pso_safe(@"fused_kv_sconv_dynamic_cache");
        pso_q_rel_prep          = make_pso_safe(@"fused_q_rel_prep");
        pso_q_rel_clip_pf       = make_pso_safe(@"q_rel_clip_pf");
        pso_rel_proj_mma_pf     = make_pso(@"rel_proj_mma_pf");
        pso_attn_decode         = make_pso(@"flash_attn_decode_splitkv");
        pso_attn_split_reduce   = make_pso(@"flash_attn_splitkv_reduce_gated");
        pso_attn_prefill           = make_pso_safe(@"flash_attn_prefill_banded");
        pso_attn_prefill_gqa3      = make_pso(@"flash_attn_prefill_banded_gqa3");
        pso_attn_prefill_far_1h    = make_pso(@"flash_attn_prefill_far_1h");
        pso_attn_prefill_near_gqa3 = make_pso(@"flash_attn_prefill_near_gqa3");
        pso_post_sconv          = make_pso_safe(@"post_sconv_residual");
        pso_moe_router          = make_pso(@"moe_router_top8");
        pso_moe_router_logits   = make_pso(@"moe_router_logits_bf16");
        pso_moe_router_select   = make_pso_safe(@"moe_router_select_top8");
        pso_moe_w13_nvfp4       = make_pso_safe(@"moe_w13_swiglu_nvfp4");
        pso_moe_w2_nvfp4        = make_pso_safe(@"moe_w2_reduce_nvfp4");
        pso_moe_w13_mxfp8       = make_pso_safe(@"moe_w13_swiglu_mxfp8");
        pso_moe_w2_mxfp8        = make_pso_safe(@"moe_w2_reduce_mxfp8");
        pso_lm_head_m1          = make_pso_safe(@"lm_head_softcap_argmax_m1");
        pso_argmax_final        = make_pso(@"argmax_final_reduce");
        pso_extract_bf16        = make_pso(@"extract_submatrix_bf16");
        pso_super_attn_entry    = make_pso(@"super_attn_entry_nomessage");
        pso_super_mlp_entry     = make_pso(@"super_mlp_entry_nomessage");
        pso_bf16_gemv_qkv_3in   = make_pso(@"bf16_gemv_qkv_3in_m1");
        pso_super_kv_q_rel      = make_pso(@"super_kv_sconv_q_rel_m1");
        pso_o_proj_post_sconv   = make_pso(@"bf16_gemv_m1_post_sconv");
        pso_moe_w13_nvfp4_top8  = make_pso(@"moe_w13_nvfp4_fused_top8");
        pso_moe_w13_mxfp8_top8  = make_pso(@"moe_w13_mxfp8_fused_top8");
        pso_moe_w2_nvfp4_sconv  = make_pso(@"moe_w2_nvfp4_post_sconv");
        pso_moe_w2_mxfp8_sconv  = make_pso(@"moe_w2_mxfp8_post_sconv");
        pso_super_msg_attn_entry     = make_pso(@"super_msg_attn_entry_m1");
        pso_batched_msg_down_3x      = make_pso(@"batched_msg_down_gemv_3x_m1");
        pso_batched_msg_apply_3x     = make_pso(@"batched_msg_apply_3x_with_ss_m1");
        pso_bf16_gemv_qkv_3in_normed = make_pso(@"bf16_gemv_qkv_3in_normed_m1");
        pso_super_mlp_entry_msg      = make_pso(@"super_mlp_entry_msg_prep_m1");
        pso_msg_down_1x              = make_pso(@"msg_down_gemv_1x_m1");
        pso_msg_apply_1x             = make_pso(@"msg_apply_1x_with_ss_m1");
        pso_moe_router_from_y        = make_pso(@"moe_router_logits_from_y_m1");
        pso_moe_router_wide          = make_pso(@"moe_router_logits_wide_m1");
        pso_loop_pass_reset          = make_pso(@"loop_pass_reset_m1");
        pso_attn_decode_fast         = make_pso(@"flash_attn_decode_fast");
        pso_attn_decode_gqa3         = make_pso(@"flash_attn_decode_gqa3");
        pso_moe_w13_nvfp4_top8_v2    = make_pso(@"moe_w13_nvfp4_fused_top8_v2");
        pso_moe_w2_nvfp4_fast_sconv  = make_pso(@"moe_w2_nvfp4_fast_sconv");
        pso_moe_w2_mxfp8_fast_sconv  = make_pso(@"moe_w2_mxfp8_fast_sconv");
        pso_o_proj_post_sconv_wide   = make_pso(@"bf16_gemv_m1_post_sconv_wide");
        pso_moe_w13_nvfp4_2304       = make_pso(@"moe_w13_nvfp4_fast_2304");
        pso_moe_w13_nvfp4_1152_u4    = make_pso(@"moe_w13_nvfp4_fast_1152_u4");
        pso_moe_w13_mxfp8_prescored  = make_pso(@"moe_w13_mxfp8_fast_prescored");
        pso_super_attn_entry_288     = make_pso(@"super_attn_entry_nomessage_288");
        pso_super_mlp_entry_288      = make_pso(@"super_mlp_entry_nomessage_288");
        pso_super_msg_attn_entry_288 = make_pso(@"super_msg_attn_entry_288");
        pso_super_mlp_entry_msg_288  = make_pso(@"super_mlp_entry_msg_prep_288");
        pso_moe_w2_nvfp4_u4_sconv    = make_pso(@"moe_w2_nvfp4_u4_sconv");
        pso_capture_mtp_hidden         = make_pso(@"capture_mtp_hidden_bf16");
        pso_super_attn_entry_288_b     = make_pso(@"super_attn_entry_nomessage_288_b");
        pso_super_mlp_entry_288_b      = make_pso(@"super_mlp_entry_nomessage_288_b");
        pso_super_msg_attn_entry_288_b = make_pso(@"super_msg_attn_entry_288_b");
        pso_super_mlp_entry_msg_288_b  = make_pso(@"super_mlp_entry_msg_prep_288_b");
        pso_loop_pass_reset_288_b      = make_pso(@"loop_pass_reset_288_b");
        auto make_pso_m = [&](NSString* name, uint32_t m_val) -> id<MTLComputePipelineState> {
            MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
            [fcv setConstantValue:&m_val type:MTLDataTypeUInt atIndex:0];
            NSError* ferr = nil;
            id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&ferr];
            if (!fn) {
                throw std::runtime_error(std::string("Metal function not found/spec error: ") +
                    name.UTF8String + " " + (ferr ? ferr.localizedDescription.UTF8String : ""));
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                throw std::runtime_error(std::string("PSO compile error for ") + name.UTF8String + ": " + perr.localizedDescription.UTF8String);
            }
            return pso;
        };
        pso_batched_rmsnorm_3x_ss_b    = make_pso(@"batched_rmsnorm_3x_from_ss_b");
        pso_rmsnorm_1x_ss_b            = make_pso(@"rmsnorm_1x_from_ss_b");
        pso_super_kv_q_rel_b           = make_pso(@"super_kv_sconv_q_rel_b");
        pso_attn_decode_fast_strided   = make_pso(@"flash_attn_decode_fast_strided");
        pso_attn_reduce_strided        = make_pso(@"flash_attn_splitkv_reduce_gated_strided");
        pso_moe_select_dedup_b         = make_pso(@"moe_select_top8_and_dedup_b");
        pso_moe_w13_nvfp4_q1           = make_pso(@"moe_w13_nvfp4_q1");
        pso_moe_w13_nvfp4_q2           = make_pso(@"moe_w13_nvfp4_q2");
        pso_moe_w13_nvfp4_q3           = make_pso(@"moe_w13_nvfp4_q3");
        pso_moe_w13_nvfp4_q4           = make_pso(@"moe_w13_nvfp4_q4");
        pso_moe_w2_nvfp4_q1            = make_pso(@"moe_w2_nvfp4_q1");
        pso_moe_w2_nvfp4_q2            = make_pso(@"moe_w2_nvfp4_q2");
        pso_moe_w2_nvfp4_q3            = make_pso(@"moe_w2_nvfp4_q3");
        pso_moe_w2_nvfp4_q4            = make_pso(@"moe_w2_nvfp4_q4");
        pso_moe_w13_mxfp8_q1           = make_pso(@"moe_w13_mxfp8_q1");
        pso_moe_w13_mxfp8_q2           = make_pso(@"moe_w13_mxfp8_q2");
        pso_moe_w13_mxfp8_q3           = make_pso(@"moe_w13_mxfp8_q3");
        pso_moe_w13_mxfp8_q4           = make_pso(@"moe_w13_mxfp8_q4");
        pso_moe_w2_mxfp8_q1            = make_pso(@"moe_w2_mxfp8_q1");
        pso_moe_w2_mxfp8_q2            = make_pso(@"moe_w2_mxfp8_q2");
        pso_moe_w2_mxfp8_q3            = make_pso(@"moe_w2_mxfp8_q3");
        pso_moe_w2_mxfp8_q4            = make_pso(@"moe_w2_mxfp8_q4");
        pso_post_mlp_sconv_reduce_b    = make_pso(@"post_mlp_sconv_reduce_b");
        pso_argmax_final_b             = make_pso(@"argmax_final_reduce_b");
        for (uint32_t m = 1; m <= 8; ++m) {
            pso_batched_msg_down_3x_b[m] = make_pso_m(@"batched_msg_down_gemv_3x_b", m);
            pso_batched_msg_apply_3x_b[m]= make_pso_m(@"batched_msg_apply_3x_with_ss_b", m);
            pso_msg_down_1x_b[m]         = make_pso_m(@"msg_down_gemv_1x_b", m);
            pso_msg_apply_1x_b[m]        = make_pso_m(@"msg_apply_1x_with_ss_b", m);
            pso_qkv_single_b[m]          = make_pso_m(@"bf16_gemv_qkv_single_b", m);
            pso_qkv_3in_b[m]             = make_pso_m(@"bf16_gemv_qkv_3in_b", m);
            pso_o_proj_post_sconv_b[m]   = make_pso_m(@"bf16_gemv_o_proj_post_sconv_b", m);
            pso_moe_router_wide_b[m]     = make_pso_m(@"moe_router_wide_b", m);
            pso_lm_head_argmax_b[m]      = make_pso_m(@"lm_head_softcap_argmax_b", m);
            pso_target_lm_top2_b[m]      = make_pso_m(@"target_lm_head_bf16_top2_b", m);
        }
        pso_target_prep_f16              = make_pso(@"target_prep_x_f16_t");
        pso_target_lm_exact_argmax       = make_pso(@"target_lm_head_exact_f32_argmax_b");
        pso_dspark_fold_w         = make_pso(@"dspark_fold_markov_weight");
        pso_dspark_fold_b         = make_pso(@"dspark_fold_markov_bias");
        pso_dspark_mix_norm       = make_pso(@"dspark_mix_dflare_norm");
        pso_dspark_ctx_kv_small   = make_pso(@"dspark_ctx_kv_proj_small");
        pso_dspark_ctx_knorm_rope = make_pso(@"dspark_ctx_knorm_rope_write");
        pso_dspark_embed_block8   = make_pso(@"dspark_embed_block8");
        pso_dspark_add_rmsnorm8   = make_pso(@"dspark_add_rmsnorm_block8");
        pso_dspark_gemm8          = make_pso(@"dspark_gemm_block8");
        pso_dspark_mlp_swiglu8    = make_pso(@"dspark_mlp_gate_up_swiglu_block8");
        pso_dspark_qk_rope8       = make_pso(@"dspark_qk_norm_rope_block8");
        pso_dspark_attn_bidir8    = make_pso(@"dspark_attn_bidir_block8");
        pso_dspark_attn_reduce8   = make_pso(@"dspark_attn_bidir_reduce");
        pso_dspark_prep_f16       = make_pso(@"dspark_prep_x_f16_sum");
        for (uint32_t c = 1; c <= 7; ++c) {
            pso_dspark_lm_q4_screen[c] = make_pso_m(@"dspark_lm_head_q4_screen", c);
        }
        pso_dspark_markov_ctx     = make_pso(@"dspark_markov_context");
        pso_dspark_markov_gru     = make_pso(@"dspark_markov_gru_step");
        pso_dspark_markov_score   = make_pso(@"dspark_markov_score_4096");
        pso_dspark_markov_pick    = make_pso(@"dspark_markov_pick_winner");
        pso_dspark_markov_pick_gru= make_pso(@"dspark_markov_pick_and_gru");
        // DFlash 2 Native Metal Drafter PSOs
        pso_df2_gemm_t8                = make_pso(@"dflash2_gemm_t8");
        pso_df2_gemm_t8_q8             = make_pso(@"dflash2_gemm_t8_q8");
        pso_df2_gemm_pf_q8             = make_pso(@"dflash2_gemm_prefill_q8");
        pso_df2_rmsnorm                = make_pso(@"dflash2_rmsnorm_2304");
        pso_df2_ctx_knorm_rope_all5    = make_pso(@"dflash2_ctx_knorm_rope_all5");
        pso_df2_embed_in_norm8         = make_pso(@"dflash2_embed_and_in_norm_block8");
        pso_df2_fused_conv_kp_pre      = make_pso(@"dflash2_fused_conv_kp_pre");
        pso_df2_dyn_conv_post_add_norm = make_pso(@"dflash2_dyn_conv_post_add_rmsnorm");
        pso_df2_qk_rope8               = make_pso(@"dflash2_qk_norm_rope_block8");
        pso_df2_attn_mma8              = make_pso(@"dflash2_attn_bidir_mma8");
        pso_df2_attn_reduce8           = make_pso(@"dflash2_attn_bidir_reduce");
        pso_df2_mlp_swiglu_q8          = make_pso(@"dflash2_mlp_gate_up_swiglu_q8");
        pso_df2_lm_bf16_top16          = make_pso(@"dflash2_lm_head_bf16_top16");
        pso_df2_top16_reduce           = make_pso(@"dflash2_top16_reduce");
        pso_df2_lm_q4_top4             = make_pso(@"dflash2_lm_head_q4_top4");
        pso_df2_top32_rescore          = make_pso(@"dflash2_top32_rescore_bf16_top16");
        pso_df2_select                 = make_pso(@"dflash2_candidate_select");
        pso_df2_select_sample          = make_pso(@"dflash2_candidate_select_sample");
        pso_target_lm_logits_b         = make_pso(@"target_lm_head_bf16_logits_b");
        pso_target_logits_row_stats    = make_pso(@"target_logits_row_stats");
        pso_target_logits_collect      = make_pso(@"target_logits_collect_nucleus");

        // Sprint 5A/5C + P6a + P7c-3: 4-Queue (BM64/BM32/BM16/BM8) FP16-MMA Prefill MoE Grouped GEMM
        pso_bf16_to_f16_vec8       = make_pso(@"bf16_to_f16_vec8");
        pso_bf16_to_f16_vec8_s128  = make_pso(@"bf16_to_f16_vec8_s128");
        pso_f16_gemm_qkv_scatter_64x64 = make_pso(@"f16_gemm_qkv_scatter_64x64");
        pso_f16_gemm_pf_64x64      = make_pso(@"f16_gemm_prefill_64x64");
        pso_f16_gemm_pf_32x64      = make_pso(@"f16_gemm_prefill_32x64");
        pso_moe_pf_sort_tiles      = make_pso(@"moe_pf_sort_build_tiles");
        pso_pack_f16_row_64x32     = make_pso(@"pack_f16_row_to_tiled_64x32");
        pso_f16_gemm_qkv_scatter_64x64_pk = make_pso(@"f16_gemm_qkv_scatter_64x64_packed");
        pso_f16_gemm_o_pk_64x64    = make_pso(@"f16_gemm_o_packed_64x64");
        pso_f16_gemm_o_pk_32x64    = make_pso(@"f16_gemm_o_packed_32x64");
        pso_moe_pf_w13_nvfp4_bm64  = make_pso(@"moe_pf_w13_swiglu_nvfp4_bm64");
        pso_moe_pf_w13_nvfp4       = make_pso(@"moe_pf_w13_swiglu_nvfp4");
        pso_moe_pf_w13_nvfp4_bm16  = make_pso(@"moe_pf_w13_swiglu_nvfp4_bm16");
        pso_moe_pf_w13_nvfp4_bm8   = make_pso(@"moe_pf_w13_swiglu_nvfp4_bm8");
        pso_moe_pf_w2_nvfp4_bm64   = make_pso(@"moe_pf_w2_nvfp4_bm64");
        pso_moe_pf_w2_nvfp4        = make_pso(@"moe_pf_w2_nvfp4");
        pso_moe_pf_w2_nvfp4_bm16   = make_pso(@"moe_pf_w2_nvfp4_bm16");
        pso_moe_pf_w2_nvfp4_bm8    = make_pso(@"moe_pf_w2_nvfp4_bm8");
        pso_moe_pf_w13_mxfp8_bm64  = make_pso(@"moe_pf_w13_swiglu_mxfp8_bm64");
        pso_moe_pf_w13_mxfp8       = make_pso(@"moe_pf_w13_swiglu_mxfp8");
        pso_moe_pf_w13_mxfp8_bm16  = make_pso(@"moe_pf_w13_swiglu_mxfp8_bm16");
        pso_moe_pf_w13_mxfp8_bm8   = make_pso(@"moe_pf_w13_swiglu_mxfp8_bm8");
        pso_moe_pf_w2_mxfp8_bm64   = make_pso(@"moe_pf_w2_mxfp8_bm64");
        pso_moe_pf_w2_mxfp8        = make_pso(@"moe_pf_w2_mxfp8");
        pso_moe_pf_w2_mxfp8_bm16   = make_pso(@"moe_pf_w2_mxfp8_bm16");
        pso_moe_pf_w2_mxfp8_bm8    = make_pso(@"moe_pf_w2_mxfp8_bm8");
        pso_moe_pf_reduce          = make_pso_safe(@"moe_pf_reduce_top8");
        {
            static constexpr float kC1[16] = {
                 0.0f,  0.5f,  1.0f, 0.0f,  2.0f, 0.0f,  4.0f, 0.0f,
                -0.0f, -0.5f, -1.0f, 0.0f, -2.0f, 0.0f, -4.0f, 0.0f
            };
            static constexpr float kC3[16] = {
                 0.0f,  0.0f,  0.0f,  0.5f, 0.0f,  1.0f, 0.0f,  2.0f,
                 0.0f,  0.0f,  0.0f, -0.5f, 0.0f, -1.0f, 0.0f, -2.0f
            };
            buf_lut_nvfp4_c13  = [dev newBufferWithLength:256 * 4 * sizeof(_Float16) options:MTLResourceStorageModeShared];
            buf_lut_e4m3_f32   = [dev newBufferWithLength:256 * sizeof(float)        options:MTLResourceStorageModeShared];
            buf_lut_ue8m0_p8_h = [dev newBufferWithLength:256 * sizeof(_Float16)     options:MTLResourceStorageModeShared];
            _Float16* lc = static_cast<_Float16*>(buf_lut_nvfp4_c13.contents);
            float*    le = static_cast<float*>(buf_lut_e4m3_f32.contents);
            _Float16* lu = static_cast<_Float16*>(buf_lut_ue8m0_p8_h.contents);
            for (int b = 0; b < 256; ++b) {
                int n0 = b & 0xF, n1 = (b >> 4) & 0xF;
                lc[b * 4 + 0] = (_Float16)kC1[n0]; lc[b * 4 + 1] = (_Float16)kC1[n1];
                lc[b * 4 + 2] = (_Float16)kC3[n0]; lc[b * 4 + 3] = (_Float16)kC3[n1];
                uint16_t h16 = (uint16_t)(((b & 0x80) << 8) | ((b & 0x7F) << 7));
                _Float16 hf;
                std::memcpy(&hf, &h16, sizeof(hf));
                le[b] = (float)hf;
                float uv = (b == 0) ? 0.0f : std::ldexp(1.0f, b - 119);
                if (uv > 65504.0f) uv = 65504.0f;
                lu[b] = (_Float16)uv;
            }
        }
        // Sprint 5B/5C + P6b: 0-ULP Shifted FP16-MMA Prefill Dense GEMMs & Single-Launch Fused Scatter QKV
        pso_bf16_gemm_qkv_scatter_64x64 = make_pso(@"bf16_gemm_qkv_scatter_64x64");
        pso_bf16_gemm_pf_64x64_f16      = make_pso(@"bf16_gemm_prefill_64x64_f16");
        pso_bf16_gemm_pf_h16      = make_pso(@"bf16_gemm_prefill_h16");
        pso_bf16_gemm_pf_h16_sk   = make_pso(@"bf16_gemm_prefill_h16_splitk");
        pso_bf16_gemm_sk_reduce   = make_pso(@"bf16_gemm_splitk_reduce");
        pso_bf16_gemm_pf_16x32    = make_pso_safe(@"bf16_gemm_prefill_16x32");
        pso_msg_apply_pf_h16            = make_pso_safe(@"msg_gate_apply_prefill_h16");
        pso_rmsnorm_f32_bf16_reg576     = make_pso_safe(@"rmsnorm_f32_to_bf16_reg576");
        pso_rmsnorm_f32_bf16_3x_reg576  = make_pso_safe(@"rmsnorm_f32_to_bf16_3x_reg576");
        pso_unweighted_bf16_f32_reg576  = make_pso_safe(@"unweighted_rmsnorm_bf16_f32_reg576");
        pso_unweighted_f32_f32_reg576   = make_pso_safe(@"unweighted_rmsnorm_f32_f32_reg576");
        pso_attn_lid0_entry_pf_576      = make_pso_safe(@"attn_lid0_entry_pf_576");
        pso_msg_prep_3x_pf_576          = make_pso_safe(@"msg_gate_prep_cat_3x_pf_576");
        pso_msg_prep_1x_pf_576          = make_pso_safe(@"msg_gate_prep_cat_1x_pf_576");
        pso_loop_pass_reset_pf_576      = make_pso_safe(@"loop_pass_reset_pf_576");
        pso_depth_attn_pf_q4k1          = make_pso_safe(@"depth_attention_pf_q4k1");
        for (uint32_t k = 1u; k <= 4u; ++k) {
            MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
            [cv setConstantValue:&k type:MTLDataTypeUInt atIndex:1];
            NSError* ferr = nil;
            id<MTLFunction> fq1 = [lib_safe newFunctionWithName:@"depth_attention_pf_q1" constantValues:cv error:&ferr];
            if (!fq1) throw std::runtime_error("Missing depth_attention_pf_q1");
            pso_depth_attn_pf_q1[k] = [dev newComputePipelineStateWithFunction:fq1 error:&ferr];
            id<MTLFunction> fq3 = [lib_safe newFunctionWithName:@"depth_attention_pf_q3" constantValues:cv error:&ferr];
            if (!fq3) throw std::runtime_error("Missing depth_attention_pf_q3");
            pso_depth_attn_pf_q3[k] = [dev newComputePipelineStateWithFunction:fq3 error:&ferr];
        }
        pso_post_sconv_par        = make_pso_safe(@"post_sconv_residual_par");
        pso_post_sconv_moe_reduce_par = make_pso_safe(@"post_sconv_moe_reduce_fused_par");
        pso_kv_sconv_static_par   = make_pso_safe(@"fused_kv_sconv_static_par");
        pso_kv_sconv_dynamic_par  = make_pso_safe(@"fused_kv_sconv_dynamic_par");
        pso_sconv_tail3           = make_pso(@"update_sconv_state_tail3");
    }

    void load_weights(const std::string& model_dir) {
        inkling::SafeTensorsFile sf;
        sf.open(model_dir + "/model-00001-of-00001.safetensors");

        // Collect copy jobs to run in parallel across 12 CPU threads (~8x faster load!)
        // mode: 0=memcpy, 1=bf16_to_f32, 2=nvfp4 flat, 3=mxfp8 flat,
        //       4=nvfp4 128B 8-row tile [E,288,k_blks,8] uint4, 5=nvfp4 scale tile [E,288,k_blks,8] uint16,
        //       6=mxfp8 256B 8-row tile [E,288,k_blks,8,32B],   7=mxfp8 scale tile [E,288,k_blks,8] uint8
        struct CopyJob {
            void* dst;
            const void* src;
            size_t nbytes;
            uint8_t mode;
            uint32_t k_blks = 0;
        };
        std::vector<CopyJob> jobs;
        jobs.reserve(600);

        auto copy_t = [&](const std::string& k, uint8_t mode = 0, uint32_t k_blks = 0) -> id<MTLBuffer> {
            const auto& ti = sf.info(k);
            id<MTLBuffer> b = make_buf(ti.nbytes(), nullptr, false);
            jobs.push_back({b.contents, sf.ptr(k), ti.nbytes(), mode, k_blks});
            return b;
        };

        w_embed      = copy_t("model.llm.embed.weight");
        w_embed_norm = copy_t("model.llm.embed_norm.weight");
        w_final_norm = copy_t("model.llm.norm.weight");
        w_out_query  = copy_t("model.llm.attn_res.output_query");

        {
            const uint8_t* p = sf.ptr("model.llm.unembed.weight");
            size_t nb = size_t(kVocabUnpad) * kHidden * 2;
            w_unembed = make_buf(nb, nullptr, false);
            jobs.push_back({w_unembed.contents, p, nb, false});
        }

        {
            const float* q_mlp = reinterpret_cast<const float*>(sf.ptr("model.llm.middle_cycle_cross_pass_queries"));
            const float* kv    = reinterpret_cast<const float*>(sf.ptr("model.llm.middle_cycle_cross_pass_kv_queries"));
            for (int i = 0; i < 12; ++i) {
                w_msg_q[i] = make_buf(4 * kHidden * sizeof(float), nullptr, false);
                float* dst = static_cast<float*>(w_msg_q[i].contents);
                std::memcpy(dst + 0 * kHidden, q_mlp + (i * 2 + 0) * kHidden, kHidden * sizeof(float));
                std::memcpy(dst + 1 * kHidden, kv    + (i * 2 + 0) * kHidden, kHidden * sizeof(float));
                std::memcpy(dst + 2 * kHidden, kv    + (i * 2 + 1) * kHidden, kHidden * sizeof(float));
                std::memcpy(dst + 3 * kHidden, q_mlp + (i * 2 + 1) * kHidden, kHidden * sizeof(float));
            }
        }

        for (int lid = 0; lid < int(kNumLayers); ++lid) {
            LayerWeights& L = layers[lid];
            L.full           = is_full_layer(lid);
            L.looped         = is_loop_layer(lid);
            L.mxfp8          = is_mxfp8_layer(lid);
            L.block_boundary = (lid % 6 == 0);

            std::string lp = "model.llm.layers." + std::to_string(lid) + ".";
            if (lid > 0) {
                L.attn_res_q = copy_t("model.llm.attn_res.attn_queries." + std::to_string(lid - 1));
            }
            L.mlp_res_q = copy_t("model.llm.attn_res.mlp_queries." + std::to_string(lid));

            if (L.full) {
                L.q_in_norm = copy_t(lp + "q_input_norm.weight");
                L.k_in_norm = copy_t(lp + "k_input_norm.weight");
                L.v_in_norm = copy_t(lp + "v_input_norm.weight");
            } else {
                L.attn_norm = copy_t(lp + "attn_norm.weight");
            }
            L.mlp_norm = copy_t(lp + "mlp_norm.weight");

            size_t row_bytes = kHidden * 2;
            if (!L.full) {
                L.w_qkvrg_all = make_buf(8600 * row_bytes, nullptr, false);
                uint8_t* d = static_cast<uint8_t*>(L.w_qkvrg_all.contents);
                jobs.push_back({d + 0    * row_bytes, sf.ptr(lp + "attn.wq_du.weight"),          3072 * row_bytes, false});
                jobs.push_back({d + 3072 * row_bytes, sf.ptr(lp + "attn.wr_du.weight"),           384 * row_bytes, false});
                jobs.push_back({d + 3456 * row_bytes, sf.ptr(lp + "attn.gate_attn.weight"),      3072 * row_bytes, false});
                jobs.push_back({d + 6528 * row_bytes, sf.ptr(lp + "attn.attn_sink_proj.weight"),   24 * row_bytes, false});
                jobs.push_back({d + 6552 * row_bytes, sf.ptr(lp + "attn.wk_dv.weight"),          1024 * row_bytes, false});
                jobs.push_back({d + 7576 * row_bytes, sf.ptr(lp + "attn.wv_dv.weight"),          1024 * row_bytes, false});
                L.k_sconv_w = copy_t(lp + "attn.k_sconv.weight");
                L.v_sconv_w = copy_t(lp + "attn.v_sconv.weight");
            } else {
                L.w_qkvrg_all = make_buf(6552 * row_bytes, nullptr, false);
                uint8_t* d = static_cast<uint8_t*>(L.w_qkvrg_all.contents);
                jobs.push_back({d + 0    * row_bytes, sf.ptr(lp + "attn.wq_du.weight"),          3072 * row_bytes, false});
                jobs.push_back({d + 3072 * row_bytes, sf.ptr(lp + "attn.wr_du.weight"),           384 * row_bytes, false});
                jobs.push_back({d + 3456 * row_bytes, sf.ptr(lp + "attn.gate_attn.weight"),      3072 * row_bytes, false});
                jobs.push_back({d + 6528 * row_bytes, sf.ptr(lp + "attn.attn_sink_proj.weight"),   24 * row_bytes, false});

                L.w_k_all = make_buf(1056 * row_bytes, nullptr, false);
                uint8_t* dk = static_cast<uint8_t*>(L.w_k_all.contents);
                jobs.push_back({dk + 0    * row_bytes, sf.ptr(lp + "attn.wk_dv.weight"),           1024 * row_bytes, false});
                jobs.push_back({dk + 1024 * row_bytes, sf.ptr(lp + "attn.k_sconv.weight_proj"),      32 * row_bytes, false});

                L.w_v_all = make_buf(1056 * row_bytes, nullptr, false);
                uint8_t* dv = static_cast<uint8_t*>(L.w_v_all.contents);
                jobs.push_back({dv + 0    * row_bytes, sf.ptr(lp + "attn.wv_dv.weight"),           1024 * row_bytes, false});
                jobs.push_back({dv + 1024 * row_bytes, sf.ptr(lp + "attn.v_sconv.weight_proj"),      32 * row_bytes, false});

                L.k_sconv_w = copy_t(lp + "attn.k_sconv.static_w");
                L.v_sconv_w = copy_t(lp + "attn.v_sconv.static_w");
            }

            L.w_o          = copy_t(lp + "attn.wo_ud.weight");
            // P7b: Prefill-only pre-shifted (*128) FP16 mirrors (parallel mode=8, zero Decode impact!)
            {
                L.w_qkvg_pf_f16 = make_buf(8192 * row_bytes, nullptr, false);
                uint8_t* dp = static_cast<uint8_t*>(L.w_qkvg_pf_f16.contents);
                jobs.push_back({dp +    0 * row_bytes, sf.ptr(lp + "attn.wq_du.weight"),     3072 * row_bytes, 8});
                jobs.push_back({dp + 3072 * row_bytes, sf.ptr(lp + "attn.gate_attn.weight"), 3072 * row_bytes, 8});
                jobs.push_back({dp + 6144 * row_bytes, sf.ptr(lp + "attn.wk_dv.weight"),     1024 * row_bytes, 8});
                jobs.push_back({dp + 7168 * row_bytes, sf.ptr(lp + "attn.wv_dv.weight"),     1024 * row_bytes, 8});

                size_t wo_nb = size_t(kHidden) * kQDim * 2;
                L.w_o_pf_f16 = make_buf(wo_nb, nullptr, false);
                jobs.push_back({L.w_o_pf_f16.contents, sf.ptr(lp + "attn.wo_ud.weight"), wo_nb, 8});
            }
            L.q_l2_scale   = copy_t(lp + "attn.q_l2_clip.scale");
            L.rel_l2_scale = copy_t(lp + "attn.rel_l2_clip.scale");
            L.rel_proj     = copy_t(lp + "attn.rel_logits_proj.proj");
            L.attn_sconv_w = copy_t(lp + "attn_sconv.weight");
            L.mlp_sconv_w  = copy_t(lp + "mlp_sconv.weight");

            if (L.looped) {
                const char* cnames[4] = {"attn", "k", "v", "mlp"};
                for (int c = 0; c < 4; ++c) {
                    std::string cp = lp + "controllers." + cnames[c] + ".";
                    L.ctrl[c].down_w   = copy_t(cp + "down_weight");
                    L.ctrl[c].forget_w = copy_t(cp + "forget_weight");
                    L.ctrl[c].gain_w   = copy_t(cp + "gain_weight");
                }
            }

            L.router_w    = copy_t(lp + "mlp.gate.weight");
            L.router_bias = copy_t(lp + "mlp.gate.bias");

            if (!L.mxfp8) {
                L.w13_q = copy_t(lp + "mlp.experts.w13_weight",       4, 72u);
                L.w13_s = copy_t(lp + "mlp.experts.w13_weight_scale", 5, 72u);
                L.w2_q  = copy_t(lp + "mlp.experts.w2_weight",        4, 36u);
                L.w2_s  = copy_t(lp + "mlp.experts.w2_weight_scale",  5, 36u);
            } else {
                L.w13_q = copy_t(lp + "mlp.experts.w13_weight",       6, 72u);
                L.w13_s = copy_t(lp + "mlp.experts.w13_weight_scale", 7, 72u);
                L.w2_q  = copy_t(lp + "mlp.experts.w2_weight",        6, 36u);
                L.w2_s  = copy_t(lp + "mlp.experts.w2_weight_scale",  7, 36u);
            }

            if (!L.mxfp8) {
                auto make_gs = [&](const std::string& base) -> id<MTLBuffer> {
                    const float* amax  = reinterpret_cast<const float*>(sf.ptr(base + "_amax"));
                    const float* denom = reinterpret_cast<const float*>(sf.ptr(base + "_outer_scale_denominator"));
                    // Match MLX checkpoint.py + fp_quantized.h exact FP32 inv_scale_enc, then exact 2^22 shift (0 ULP!)
                    float scale2688 = 2688.0f / denom[0];
                    id<MTLBuffer> b = make_buf(kNumExperts * sizeof(float), nullptr, false);
                    float* dst = static_cast<float*>(b.contents);
                    for (uint32_t e = 0; e < kNumExperts; ++e) {
                        float gs_mlx = amax[e] * scale2688;
                        float inv_scale_enc = gs_mlx / 2688.0f;
                        dst[e] = inv_scale_enc * 4194304.0f;
                    }
                    return b;
                };
                L.w13_gs = make_gs(lp + "mlp.experts.w13_weight");
                L.w2_gs  = make_gs(lp + "mlp.experts.w2_weight");
            }
        }

        // Execute all copies & lossless in-place weight pre-packing in parallel across 12 CPU threads!
        constexpr int nthreads = 12;
        std::atomic<size_t> next_job{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < nthreads; ++t) {
            threads.emplace_back([&]() {
                while (true) {
                    size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= jobs.size()) break;
                    const auto& j = jobs[idx];
                    if (j.mode == 0) {
                        std::memcpy(j.dst, j.src, j.nbytes);
                    } else if (j.mode == 1) {
                        float* dst = static_cast<float*>(j.dst);
                        const uint16_t* s16 = static_cast<const uint16_t*>(j.src);
                        for (size_t i = 0; i < j.nbytes; ++i) dst[i] = bf16_to_f32_cpu(s16[i]);
                    } else if (j.mode == 2) {
                        // Lossless NVFP4 nibble pack: [n0,n1,n2,n3,n4,n5,n6,n7] -> [n0,n2,n4,n6, n1,n3,n5,n7]
                        uint32_t* d32 = static_cast<uint32_t*>(j.dst);
                        const uint32_t* s32 = static_cast<const uint32_t*>(j.src);
                        size_t n = j.nbytes >> 2;
                        for (size_t i = 0; i < n; ++i) {
                            uint32_t v = s32[i];
                            d32[i] = (v & 0x0000000Fu)
                                   | ((v & 0x00000F00u) >> 4)
                                   | ((v & 0x000F0000u) >> 8)
                                   | ((v & 0x0F000000u) >> 12)
                                   | ((v & 0x000000F0u) << 12)
                                   | ((v & 0x0000F000u) << 8)
                                   | ((v & 0x00F00000u) << 4)
                                   | (v & 0xF0000000u);
                        }
                    } else if (j.mode == 3) {
                        // Lossless MXFP8 byte pack: [b0,b1,b2,b3] -> [b0,b2,b1,b3]
                        uint32_t* d32 = static_cast<uint32_t*>(j.dst);
                        const uint32_t* s32 = static_cast<const uint32_t*>(j.src);
                        size_t n = j.nbytes >> 2;
                        for (size_t i = 0; i < n; ++i) {
                            uint32_t v = s32[i];
                            d32[i] = (v & 0xFF0000FFu)
                                   | ((v & 0x0000FF00u) << 8)
                                   | ((v & 0x00FF0000u) >> 8);
                        }
                    } else if (j.mode == 4) {
                        // Lossless NVFP4 nibble pack + 128-byte 8-row cache-line tile [E, 288, k_blks, 8] uint4!
                        uint32_t* d32 = static_cast<uint32_t*>(j.dst);
                        const uint32_t* s32 = static_cast<const uint32_t*>(j.src);
                        uint32_t kb = j.k_blks;
                        for (size_t e = 0; e < kNumExperts; ++e) {
                            for (size_t rb = 0; rb < 288; ++rb) {
                                uint32_t* dp = d32 + ((e * 288 + rb) * kb * 8) * 4;
                                const uint32_t* sp_base = s32 + (e * 2304 + rb * 8) * kb * 4;
                                for (size_t b = 0; b < kb; ++b) {
                                    for (size_t r8 = 0; r8 < 8; ++r8) {
                                        const uint32_t* sr = sp_base + (r8 * kb + b) * 4;
                                        for (int w = 0; w < 4; ++w) {
                                            uint32_t v = sr[w];
                                            *dp++ = (v & 0x0000000Fu)
                                                  | ((v & 0x00000F00u) >> 4)
                                                  | ((v & 0x000F0000u) >> 8)
                                                  | ((v & 0x0F000000u) >> 12)
                                                  | ((v & 0x000000F0u) << 12)
                                                  | ((v & 0x00000F000u) << 8)
                                                  | ((v & 0x00F00000u) << 4)
                                                  | (v & 0xF0000000u);
                                        }
                                    }
                                }
                            }
                        }
                    } else if (j.mode == 5) {
                        // Lossless NVFP4 scale 16-byte 8-row tile [E, 288, k_blks, 8] uint16!
                        uint16_t* d16 = static_cast<uint16_t*>(j.dst);
                        const uint16_t* s16 = static_cast<const uint16_t*>(j.src);
                        uint32_t kb = j.k_blks;
                        for (size_t e = 0; e < kNumExperts; ++e) {
                            for (size_t rb = 0; rb < 288; ++rb) {
                                uint16_t* dp = d16 + (e * 288 + rb) * kb * 8;
                                const uint16_t* sp_base = s16 + (e * 2304 + rb * 8) * kb;
                                for (size_t b = 0; b < kb; ++b) {
                                    for (size_t r8 = 0; r8 < 8; ++r8) {
                                        *dp++ = sp_base[r8 * kb + b];
                                    }
                                }
                            }
                        }
                    } else if (j.mode == 6) {
                        // Lossless MXFP8 byte pack + 256-byte 8-row cache-line tile [E, 288, k_blks, 8, 32B]!
                        uint32_t* d32 = static_cast<uint32_t*>(j.dst);
                        const uint32_t* s32 = static_cast<const uint32_t*>(j.src);
                        uint32_t kb = j.k_blks;
                        for (size_t e = 0; e < kNumExperts; ++e) {
                            for (size_t rb = 0; rb < 288; ++rb) {
                                uint32_t* dp = d32 + ((e * 288 + rb) * kb * 8) * 8;
                                const uint32_t* sp_base = s32 + (e * 2304 + rb * 8) * kb * 8;
                                for (size_t b = 0; b < kb; ++b) {
                                    for (size_t r8 = 0; r8 < 8; ++r8) {
                                        const uint32_t* sr = sp_base + (r8 * kb + b) * 8;
                                        for (int w = 0; w < 8; ++w) {
                                            uint32_t v = sr[w];
                                            *dp++ = (v & 0xFF0000FFu)
                                                  | ((v & 0x0000FF00u) << 8)
                                                  | ((v & 0x00FF0000u) >> 8);
                                        }
                                    }
                                }
                            }
                        }
                    } else if (j.mode == 7) {
                        // Lossless MXFP8 scale 8-byte 8-row tile [E, 288, k_blks, 8] uint8!
                        uint8_t* d8 = static_cast<uint8_t*>(j.dst);
                        const uint8_t* s8 = static_cast<const uint8_t*>(j.src);
                        uint32_t kb = j.k_blks;
                        for (size_t e = 0; e < kNumExperts; ++e) {
                            for (size_t rb = 0; rb < 288; ++rb) {
                                uint8_t* dp = d8 + (e * 288 + rb) * kb * 8;
                                const uint8_t* sp_base = s8 + (e * 2304 + rb * 8) * kb;
                                for (size_t b = 0; b < kb; ++b) {
                                    for (size_t r8 = 0; r8 < 8; ++r8) {
                                        *dp++ = sp_base[r8 * kb + b];
                                    }
                                }
                            }
                        }
                    } else if (j.mode == 8) {
                        // P7b: Exact BF16 * 128.0f -> FP16 pre-shift for 16.5 TFLOP/s prefill dense GEMMs!
                        _Float16* d16 = static_cast<_Float16*>(j.dst);
                        const uint16_t* s16 = static_cast<const uint16_t*>(j.src);
                        size_t n = j.nbytes >> 1;
                        for (size_t i = 0; i < n; ++i) d16[i] = _Float16(bf16_to_f32_cpu(s16[i]) * 128.0f);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();

        // Pre-pack looped layers' MessageGate weights contiguously for Sprint 2 E2b batched kernels (~1 ms!)
        for (int lid = 6; lid < 18; ++lid) {
            LayerWeights& L = layers[lid];
            L.ctrl_qkv_down_w = make_buf(3 * 64 * 4608 * 2, nullptr, false);
            L.ctrl_qkv_fg_w   = make_buf(3 * kHidden * 128 * 2, nullptr, false);
            L.ctrl_mlp_fg_w   = make_buf(kHidden * 128 * 2, nullptr, false);

            uint8_t* qd = static_cast<uint8_t*>(L.ctrl_qkv_down_w.contents);
            for (int g = 0; g < 3; ++g) {
                std::memcpy(qd + size_t(g) * 64 * 4608 * 2, L.ctrl[g].down_w.contents, 64 * 4608 * 2);
            }
            uint16_t* qfg = static_cast<uint16_t*>(L.ctrl_qkv_fg_w.contents);
            for (int g = 0; g < 3; ++g) {
                const uint16_t* fw = static_cast<const uint16_t*>(L.ctrl[g].forget_w.contents);
                const uint16_t* gw = static_cast<const uint16_t*>(L.ctrl[g].gain_w.contents);
                for (uint32_t d = 0; d < kHidden; ++d) {
                    uint16_t* dst = qfg + (size_t(g) * kHidden + d) * 128;
                    std::memcpy(dst,      fw + size_t(d) * 64, 64 * 2);
                    std::memcpy(dst + 64, gw + size_t(d) * 64, 64 * 2);
                }
            }
            uint16_t* mfg = static_cast<uint16_t*>(L.ctrl_mlp_fg_w.contents);
            const uint16_t* mfw = static_cast<const uint16_t*>(L.ctrl[3].forget_w.contents);
            const uint16_t* mgw = static_cast<const uint16_t*>(L.ctrl[3].gain_w.contents);
            for (uint32_t d = 0; d < kHidden; ++d) {
                uint16_t* dst = mfg + size_t(d) * 128;
                std::memcpy(dst,      mfw + size_t(d) * 64, 64 * 2);
                std::memcpy(dst + 64, mgw + size_t(d) * 64, 64 * 2);
            }
        }

        // Drafter selection: auto-detect DFlash2 (<model_dir>-DFlash2/model.safetensors or INKLING_DFLASH2_DIR)
        // unless INKLING_DRAFTER=dspark forces built-in DSpark.
        const char* drafter_env = std::getenv("INKLING_DRAFTER");
        bool want_dspark = (drafter_env && std::string(drafter_env) == "dspark");
        bool want_dflash2 = (drafter_env && std::string(drafter_env) == "dflash2");
        if (const char* en = std::getenv("INKLING_DF2_EMBED_NORM")) df2_use_embed_norm = (std::atoi(en) != 0) ? 1u : 0u;
        if (const char* lm = std::getenv("INKLING_DF2_LM")) df2_use_q4_lm = (std::string(lm) != "bf16");
        if (const char* ns = std::getenv("INKLING_DF2_ATTN_NS")) {
            int v = std::atoi(ns);
            df2_attn_ns = (v >= 0 && v <= 16) ? uint32_t(v) : 0u;
        } else {
            df2_attn_ns = 0u; // 0 = auto optimal MMA split count (1/4/8/12)
        }

        std::string df2_path;
        if (!want_dspark) {
            if (const char* df2_dir = std::getenv("INKLING_DFLASH2_DIR")) {
                std::string d(df2_dir);
                while (d.size() > 1 && d.back() == '/') d.pop_back();
                df2_path = d + "/model.safetensors";
            } else {
                std::string base(model_dir);
                while (base.size() > 1 && base.back() == '/') base.pop_back();
                df2_path = base + "-DFlash2/model.safetensors";
            }
            std::ifstream chk(df2_path);
            if (chk.good()) {
                load_dflash2_weights(df2_path);
            } else if (want_dflash2) {
                throw std::runtime_error("INKLING_DRAFTER=dflash2 requested but not found: " + df2_path);
            }
        }
        if (!use_dflash2) {
            load_dspark_weights(model_dir);
        } else {
            mtp_k = 7; // DFlash2 default: Brier-calibrated adaptive L* up to 7; override via INKLING_MTP_K!
        }
        if (const char* mk = std::getenv("INKLING_MTP_K")) {
            int k = std::atoi(mk);
            if (k >= -7 && k <= 7 && k != 0) mtp_k = k;
        }
    }

    void load_dflash2_weights(const std::string& df2_path) {
        inkling::SafeTensorsFile sf;
        sf.open(df2_path);

        // mode 0 = raw memcpy, mode 1 = reorder conv_kp [4,144,2304]->[144,4,2304], mode 2 = symmetric group-32 Q8_0!
        struct DJob {
            int mode = 0;
            void* dst = nullptr;
            void* dst_sc = nullptr;
            const void* src = nullptr;
            size_t nbytes = 0;
            uint32_t N = 0, K = 0;
        };
        std::vector<DJob> jobs;
        auto copy_d = [&](const std::string& k) -> id<MTLBuffer> {
            const auto& ti = sf.info(k);
            id<MTLBuffer> b = make_buf(ti.nbytes(), nullptr, false);
            jobs.push_back({0, b.contents, nullptr, sf.ptr(k), ti.nbytes(), 0, 0});
            return b;
        };
        auto reord_kp = [&](const std::string& k) -> id<MTLBuffer> {
            id<MTLBuffer> b = make_buf(size_t(576) * kHidden * 2, nullptr, false);
            jobs.push_back({1, b.contents, nullptr, sf.ptr(k), 0, 576, kHidden});
            return b;
        };
        auto add_q8 = [&](__strong id<MTLBuffer>& bq, __strong id<MTLBuffer>& bs, uint32_t N, uint32_t K, const void* src) {
            bq = make_buf(size_t(N) * K, nullptr, false);
            bs = make_buf(size_t(N) * (K / 32) * 2, nullptr, false);
            // Split into 256-row chunks for balanced 12-thread quantization!
            for (uint32_t r0 = 0; r0 < N; r0 += 256u) {
                uint32_t nr = std::min<uint32_t>(256u, N - r0);
                jobs.push_back({2,
                                static_cast<uint8_t*>(bq.contents) + size_t(r0) * K,
                                static_cast<uint8_t*>(bs.contents) + size_t(r0) * (K / 32) * 2,
                                static_cast<const uint8_t*>(src) + size_t(r0) * K * 2,
                                0, nr, K});
            }
        };

        add_q8(df2_fc_q8, df2_fc_sc, kHidden, 4u * kHidden, sf.ptr("fc.weight"));
        df2_hidden_norm = copy_d("hidden_norm.weight");
        df2_norm        = copy_d("norm.weight");
        df2_sel_hproj   = copy_d("candidate_selector.hidden_projection.weight");
        df2_sel_pred_cb = copy_d("candidate_selector.predecessor_codebook");
        df2_sel_succ_cb = copy_d("candidate_selector.successor_codebook");

        // Batched all-5-layer context KV Q8_0 [10240, 2304] + contiguous k_norm_all [5, 128]
        df2_all_kv_q8 = make_buf(size_t(5 * 2048) * kHidden, nullptr, false);
        df2_all_kv_sc = make_buf(size_t(5 * 2048) * (kHidden / 32) * 2, nullptr, false);
        df2_k_norm_all = make_buf(size_t(5 * 128) * 2, nullptr, false);

        for (int i = 0; i < 5; ++i) {
            DFlash2LayerWeights& DL = df2_layers[i];
            std::string lp = "layers." + std::to_string(i) + ".";
            DL.in_norm        = copy_d(lp + "input_layernorm.weight");
            DL.post_norm      = copy_d(lp + "post_attention_layernorm.weight");
            DL.q_norm         = copy_d(lp + "self_attn.q_norm.weight");
            DL.k_norm         = copy_d(lp + "self_attn.k_norm.weight");
            jobs.push_back({0, static_cast<uint8_t*>(df2_k_norm_all.contents) + size_t(i) * 128 * 2,
                            nullptr, sf.ptr(lp + "self_attn.k_norm.weight"), 128 * 2, 0, 0});
            DL.attn_conv_base = copy_d(lp + "attention_conv.base_kernel");
            DL.attn_conv_kp   = reord_kp(lp + "attention_conv.kernel_projection.weight");
            DL.mlp_conv_base  = copy_d(lp + "mlp_conv.base_kernel");
            DL.mlp_conv_kp    = reord_kp(lp + "mlp_conv.kernel_projection.weight");
            add_q8(DL.w_o_q8,    DL.w_o_sc,    kHidden, 4096u, sf.ptr(lp + "self_attn.o_proj.weight"));
            add_q8(DL.w_gate_q8, DL.w_gate_sc, 6912u, kHidden, sf.ptr(lp + "mlp.gate_proj.weight"));
            add_q8(DL.w_up_q8,   DL.w_up_sc,   6912u, kHidden, sf.ptr(lp + "mlp.up_proj.weight"));
            add_q8(DL.w_down_q8, DL.w_down_sc, kHidden, 6912u, sf.ptr(lp + "mlp.down_proj.weight"));

            // Pack q_proj[4096], k_proj[1024], v_proj[1024] into Q8_0 w_qkv_q8[6144, 2304]
            DL.w_qkv_q8 = make_buf(size_t(6144) * kHidden, nullptr, false);
            DL.w_qkv_sc = make_buf(size_t(6144) * (kHidden / 32) * 2, nullptr, false);
            const void* q_src = sf.ptr(lp + "self_attn.q_proj.weight");
            const void* k_src = sf.ptr(lp + "self_attn.k_proj.weight");
            const void* v_src = sf.ptr(lp + "self_attn.v_proj.weight");
            auto enqueue_sub = [&](id<MTLBuffer> bq, id<MTLBuffer> bs, uint32_t dst_r0, uint32_t N, const void* src) {
                for (uint32_t r0 = 0; r0 < N; r0 += 256u) {
                    uint32_t nr = std::min<uint32_t>(256u, N - r0);
                    jobs.push_back({2,
                                    static_cast<uint8_t*>(bq.contents) + size_t(dst_r0 + r0) * kHidden,
                                    static_cast<uint8_t*>(bs.contents) + size_t(dst_r0 + r0) * (kHidden / 32) * 2,
                                    static_cast<const uint8_t*>(src) + size_t(r0) * kHidden * 2,
                                    0, nr, kHidden});
                }
            };
            enqueue_sub(DL.w_qkv_q8, DL.w_qkv_sc, 0u,    4096u, q_src);
            enqueue_sub(DL.w_qkv_q8, DL.w_qkv_sc, 4096u, 1024u, k_src);
            enqueue_sub(DL.w_qkv_q8, DL.w_qkv_sc, 5120u, 1024u, v_src);
            // Also copy into batched df2_all_kv_q8[i * 2048 + 0..2047] for 1-launch 5-layer ctx KV!
            enqueue_sub(df2_all_kv_q8, df2_all_kv_sc, uint32_t(i) * 2048u + 0u,    1024u, k_src);
            enqueue_sub(df2_all_kv_q8, df2_all_kv_sc, uint32_t(i) * 2048u + 1024u, 1024u, v_src);
        }

        // Parallel copy + conv_kp reorder + Group-32 Symmetric Q8_0 quantization (~45 ms across 12 threads!)
        std::atomic<size_t> next_j{0};
        const unsigned n_th = 12;
        std::vector<std::thread> ths;
        for (unsigned t = 0; t < n_th; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    size_t idx = next_j.fetch_add(1);
                    if (idx >= jobs.size()) break;
                    const DJob& j = jobs[idx];
                    if (j.mode == 0) {
                        std::memcpy(j.dst, j.src, j.nbytes);
                    } else if (j.mode == 1) {
                        // Reorder [4, 144, 2304] -> [144, 4, 2304]
                        const uint8_t* sp = static_cast<const uint8_t*>(j.src);
                        uint8_t* dp = static_cast<uint8_t*>(j.dst);
                        size_t row_bytes = size_t(j.K) * 2;
                        for (uint32_t g = 0; g < 144u; ++g) {
                            for (uint32_t r = 0; r < 4u; ++r) {
                                std::memcpy(dp + (size_t(g) * 4u + r) * row_bytes,
                                            sp + (size_t(r) * 144u + g) * row_bytes,
                                            row_bytes);
                            }
                        }
                    } else if (j.mode == 2) {
                        // Group-32 symmetric Q8_0: sc = max(|x|) / 127.0f, q = clamp(round(x / sc), -127, 127)
                        const uint16_t* sp = static_cast<const uint16_t*>(j.src);
                        int8_t* dq = static_cast<int8_t*>(j.dst);
                        __fp16* ds = static_cast<__fp16*>(j.dst_sc);
                        uint32_t ngrp = j.K / 32u;
                        for (uint32_t r = 0; r < j.N; ++r) {
                            const uint16_t* row = sp + size_t(r) * j.K;
                            int8_t* qrow = dq + size_t(r) * j.K;
                            __fp16* srow = ds + size_t(r) * ngrp;
                            for (uint32_t g = 0; g < ngrp; ++g) {
                                const uint16_t* grp = row + g * 32u;
                                float vals[32];
                                float amax = 0.0f;
                                for (int k = 0; k < 32; ++k) {
                                    float f = bf16_to_f32_cpu(grp[k]);
                                    vals[k] = f;
                                    float af = std::fabs(f);
                                    if (af > amax) amax = af;
                                }
                                float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                                __fp16 sc_h = static_cast<__fp16>(sc);
                                float sc_f = float(sc_h);
                                float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                                srow[g] = sc_h;
                                int8_t* qg = qrow + g * 32u;
                                for (int k = 0; k < 32; ++k) {
                                    int q = int(std::nearbyint(vals[k] * inv_s));
                                    if (q < -127) q = -127; else if (q > 127) q = 127;
                                    qg[k] = static_cast<int8_t>(q);
                                }
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();

        // Build Affine-Q4 tiled draft-only w_unembed (259 MB + 65 MB) for ultra-fast Top-32 screen + exact BF16 rescore!
        if (df2_use_q4_lm) {
            uint32_t V_blks = (kVocabUnpad + 7u) / 8u;
            dspark_lm_q4 = make_buf(size_t(V_blks) * 72 * 8 * 16, nullptr, false);
            dspark_lm_sb = make_buf(size_t(V_blks) * 72 * 8 * 4, nullptr, false);
            std::memset(dspark_lm_q4.contents, 0, size_t(V_blks) * 72 * 8 * 16);
            std::memset(dspark_lm_sb.contents, 0, size_t(V_blks) * 72 * 8 * 4);
            const uint16_t* src_u = static_cast<const uint16_t*>(w_unembed.contents);
            uint32_t* dst_q4 = static_cast<uint32_t*>(dspark_lm_q4.contents);
            __fp16*   dst_sb = static_cast<__fp16*>(dspark_lm_sb.contents);
            std::vector<std::thread> qths;
            uint32_t blks_per_th = (V_blks + n_th - 1u) / n_th;
            for (unsigned t = 0; t < n_th; ++t) {
                uint32_t b0 = t * blks_per_th;
                uint32_t b1 = std::min<uint32_t>(V_blks, b0 + blks_per_th);
                if (b0 >= b1) continue;
                qths.emplace_back([&, b0, b1]() {
                    for (uint32_t blk = b0; blk < b1; ++blk) {
                        uint32_t* qblk = dst_q4 + size_t(blk) * 72 * 8 * 4;
                        __fp16*   sblk = dst_sb + size_t(blk) * 72 * 8 * 2;
                        for (uint32_t r8 = 0; r8 < 8; ++r8) {
                            uint32_t v = blk * 8 + r8;
                            if (v >= kVocabUnpad) continue;
                            const uint16_t* row = src_u + size_t(v) * kHidden;
                            for (uint32_t g = 0; g < 72; ++g) {
                                const uint16_t* grp = row + g * 32;
                                float vals[32];
                                float mn = 1e30f, mx = -1e30f;
                                for (int i = 0; i < 32; ++i) {
                                    float f = bf16_to_f32_cpu(grp[i]);
                                    vals[i] = f;
                                    if (f < mn) mn = f;
                                    if (f > mx) mx = f;
                                }
                                float sc = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
                                float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                __fp16* sp = sblk + (g * 8 + r8) * 2;
                                sp[0] = static_cast<__fp16>(sc);
                                sp[1] = static_cast<__fp16>(mn);
                                uint32_t* qp = qblk + (g * 8 + r8) * 4;
                                for (int w = 0; w < 4; ++w) {
                                    uint32_t packed = 0;
                                    for (int j = 0; j < 4; ++j) {
                                        int ql = int(std::nearbyint((vals[w * 8 + j] - mn) * inv_s));
                                        int qh = int(std::nearbyint((vals[w * 8 + j + 4] - mn) * inv_s));
                                        if (ql < 0) ql = 0; else if (ql > 15) ql = 15;
                                        if (qh < 0) qh = 0; else if (qh > 15) qh = 15;
                                        packed |= uint32_t(ql | (qh << 4)) << (j * 8);
                                    }
                                    qp[w] = packed;
                                }
                            }
                        }
                    }
                });
            }
            for (auto& th : qths) th.join();
        }

        use_dflash2 = true;
        has_mtp = true;
    }

    void load_dspark_weights(const std::string& model_dir) {
        std::string mtp_path = model_dir + "/mtp.safetensors";
        {
            std::ifstream chk(mtp_path);
            if (!chk.good()) {
                has_mtp = false;
                return;
            }
        }
        inkling::SafeTensorsFile sf;
        sf.open(mtp_path);

        // 1. Precompute BF16-rounded softmax(fuse_weight) [4, 4] matching dspark.py
        {
            const uint16_t* fw = reinterpret_cast<const uint16_t*>(sf.ptr("fuse_weight"));
            for (int r = 0; r < 4; ++r) {
                float mx = -1e30f, v[4];
                for (int c = 0; c < 4; ++c) {
                    v[c] = bf16_to_f32_cpu(fw[r * 4 + c]);
                    if (v[c] > mx) mx = v[c];
                }
                float sum = 0.0f;
                for (int c = 0; c < 4; ++c) { v[c] = std::exp(v[c] - mx); sum += v[c]; }
                for (int c = 0; c < 4; ++c) { dspark_alpha[r][c] = bf16_round_f32_cpu(v[c] / sum); }
            }
        }

        struct DJob { void* dst; const void* src; size_t nbytes; };
        std::vector<DJob> jobs;
        auto copy_d = [&](const std::string& k) -> id<MTLBuffer> {
            const auto& ti = sf.info(k);
            id<MTLBuffer> b = make_buf(ti.nbytes(), nullptr, false);
            jobs.push_back({b.contents, sf.ptr(k), ti.nbytes()});
            return b;
        };

        dspark_mask_embed    = copy_d("mask_embed");
        dspark_norm          = copy_d("norm.weight");
        dspark_markov_dflare = copy_d("markov_head.dflare_norm.weight");
        dspark_markov_w1     = copy_d("markov_head.markov_w1.weight");
        dspark_rnn_proj_w    = copy_d("markov_head.rnn_proj.weight");
        dspark_rnn_proj_b    = copy_d("markov_head.rnn_proj.bias");
        id<MTLBuffer> tmp_hout_w = copy_d("markov_head.hidden_out.weight");
        id<MTLBuffer> tmp_hout_b = copy_d("markov_head.hidden_out.bias");

        for (int i = 0; i < 3; ++i) {
            DSparkLayerWeights& DL = dspark_layers[i];
            DL.is_local    = (i == 0 || i == 2);
            std::string lp = "layers." + std::to_string(i) + ".";
            DL.dflare_norm = copy_d(lp + "dflare_norm.weight");
            DL.in_norm     = copy_d(lp + "input_layernorm.weight");
            DL.post_norm   = copy_d(lp + "post_attention_layernorm.weight");
            DL.q_norm      = copy_d(lp + "self_attn.q_norm.weight");
            DL.k_norm      = copy_d(lp + "self_attn.k_norm.weight");
            DL.k_norm_ctx  = copy_d(lp + "self_attn.k_norm_ctx.weight");
            DL.w_o         = copy_d(lp + "self_attn.o_proj.weight");
            DL.w_gate      = copy_d(lp + "mlp.gate_proj.weight");
            DL.w_up        = copy_d(lp + "mlp.up_proj.weight");
            DL.w_down      = copy_d(lp + "mlp.down_proj.weight");

            // Pack q_proj[3072], k_proj[1024], v_proj[1024] into w_qkv[5120, 2304]
            DL.w_qkv = make_buf(size_t(5120) * kHidden * 2, nullptr, false);
            uint8_t* qp = static_cast<uint8_t*>(DL.w_qkv.contents);
            jobs.push_back({qp,                              sf.ptr(lp + "self_attn.q_proj.weight"), size_t(3072) * kHidden * 2});
            jobs.push_back({qp + size_t(3072) * kHidden * 2, sf.ptr(lp + "self_attn.k_proj.weight"), size_t(1024) * kHidden * 2});
            jobs.push_back({qp + size_t(4096) * kHidden * 2, sf.ptr(lp + "self_attn.v_proj.weight"), size_t(1024) * kHidden * 2});

            // Pack k_proj_ctx[1024], v_proj_ctx[1024] into w_kv_ctx[2048, 2304]
            DL.w_kv_ctx = make_buf(size_t(2048) * kHidden * 2, nullptr, false);
            uint8_t* kp = static_cast<uint8_t*>(DL.w_kv_ctx.contents);
            jobs.push_back({kp,                              sf.ptr(lp + "self_attn.k_proj_ctx.weight"), size_t(1024) * kHidden * 2});
            jobs.push_back({kp + size_t(1024) * kHidden * 2, sf.ptr(lp + "self_attn.v_proj_ctx.weight"), size_t(1024) * kHidden * 2});
        }

        // Parallel copy of 636 MB mtp.safetensors (~35 ms)
        std::atomic<size_t> next_j{0};
        const unsigned n_th = 12;
        std::vector<std::thread> ths;
        for (unsigned t = 0; t < n_th; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    size_t idx = next_j.fetch_add(1);
                    if (idx >= jobs.size()) break;
                    std::memcpy(jobs[idx].dst, jobs[idx].src, jobs[idx].nbytes);
                }
            });
        }
        for (auto& th : ths) th.join();

        // 2. Allocate pre-folded Markov buffers + draft-only Affine-Q4 lm_head
        dspark_fold_w = make_buf(size_t(kVocabUnpad) * 256 * 2, nullptr, false);
        dspark_fold_b = make_buf(size_t(kVocabUnpad) * 4, nullptr, false);
        uint32_t V_blks = (kVocabUnpad + 7) / 8;
        dspark_lm_q4  = make_buf(size_t(V_blks) * 72 * 8 * 16, nullptr, false);
        dspark_lm_sb  = make_buf(size_t(V_blks) * 72 * 8 * 4, nullptr, false);
        std::memset(dspark_lm_q4.contents, 0, size_t(V_blks) * 72 * 8 * 16);
        std::memset(dspark_lm_sb.contents, 0, size_t(V_blks) * 72 * 8 * 4);

        // Launch one-time GPU folding of fold_w & fold_b (~18 ms) asynchronously while CPU quantizes & tiles draft lm_head!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t V = kVocabUnpad;
            [enc setComputePipelineState:pso_dspark_fold_w];
            [enc setBuffer:w_unembed offset:0 atIndex:0];
            [enc setBuffer:tmp_hout_w offset:0 atIndex:1];
            [enc setBuffer:dspark_fold_w offset:0 atIndex:2];
            [enc setBytes:&V length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((V + 7) / 8, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_dspark_fold_b];
            [enc setBuffer:w_unembed offset:0 atIndex:0];
            [enc setBuffer:tmp_hout_b offset:0 atIndex:1];
            [enc setBuffer:dspark_fold_b offset:0 atIndex:2];
            [enc setBytes:&V length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((V + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];

            // Overlap parallel CPU Affine-Q4 quantization + 128B 8-row cache-line tiling [V_blks, 72, 8] uint4!
            const uint16_t* src_u = static_cast<const uint16_t*>(w_unembed.contents);
            uint32_t* dst_q4 = static_cast<uint32_t*>(dspark_lm_q4.contents);
            __fp16*   dst_sb = static_cast<__fp16*>(dspark_lm_sb.contents);
            std::vector<std::thread> qths;
            uint32_t blks_per_th = (V_blks + n_th - 1) / n_th;
            for (unsigned t = 0; t < n_th; ++t) {
                uint32_t b0 = t * blks_per_th;
                uint32_t b1 = std::min<uint32_t>(V_blks, b0 + blks_per_th);
                if (b0 >= b1) continue;
                qths.emplace_back([&, b0, b1]() {
                    for (uint32_t blk = b0; blk < b1; ++blk) {
                        uint32_t* qblk = dst_q4 + size_t(blk) * 72 * 8 * 4;
                        __fp16*   sblk = dst_sb + size_t(blk) * 72 * 8 * 2;
                        for (uint32_t r8 = 0; r8 < 8; ++r8) {
                            uint32_t v = blk * 8 + r8;
                            if (v >= kVocabUnpad) continue;
                            const uint16_t* row = src_u + size_t(v) * kHidden;
                            for (uint32_t g = 0; g < 72; ++g) {
                                const uint16_t* grp = row + g * 32;
                                float vals[32];
                                float mn = 1e30f, mx = -1e30f;
                                for (int i = 0; i < 32; ++i) {
                                    float f = bf16_to_f32_cpu(grp[i]);
                                    vals[i] = f;
                                    if (f < mn) mn = f;
                                    if (f > mx) mx = f;
                                }
                                float sc = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
                                float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                __fp16* sp = sblk + (g * 8 + r8) * 2;
                                sp[0] = static_cast<__fp16>(sc);
                                sp[1] = static_cast<__fp16>(mn);
                                uint32_t* qp = qblk + (g * 8 + r8) * 4;
                                for (int w = 0; w < 4; ++w) {
                                    uint32_t packed = 0;
                                    for (int j = 0; j < 4; ++j) {
                                        int ql = int(std::nearbyint((vals[w * 8 + j] - mn) * inv_s));
                                        int qh = int(std::nearbyint((vals[w * 8 + j + 4] - mn) * inv_s));
                                        if (ql < 0) ql = 0; else if (ql > 15) ql = 15;
                                        if (qh < 0) qh = 0; else if (qh > 15) qh = 15;
                                        packed |= uint32_t(ql | (qh << 4)) << (j * 8);
                                    }
                                    qp[w] = packed;
                                }
                            }
                        }
                    }
                });
            }
            for (auto& th : qths) th.join();
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("Metal error folding DSpark Markov head");
            }
        }
        has_mtp = true;
    }

    int visit_to_layer(int v) const {
        if (v < 6)  return v;
        if (v < 18) return 6 + (v - 6);
        if (v < 30) return 6 + (v - 18);
        if (v < 42) return 6 + (v - 30);
        return 18 + (v - 42);
    }

    void init_caches_and_scratch() {
        for (int v = 0; v < int(kNumVisits); ++v) {
            int lid = visit_to_layer(v);
            VisitCache& vc = caches[v];
            vc.is_full = is_full_layer(lid);
            vc.kv_cap  = vc.is_full ? max_seq_len : kSwaCap;
            size_t kv_bytes = size_t(kNumKvHeads) * vc.kv_cap * kHeadDim * 2;
            vc.k_cache   = make_buf(kv_bytes);
            vc.v_cache   = make_buf(kv_bytes);
            vc.conv_k    = make_buf(3 * kKvDim * 2);
            vc.conv_v    = make_buf(3 * kKvDim * 2);
            vc.conv_attn = make_buf(3 * kHidden * 2);
            vc.conv_mlp  = make_buf(3 * kHidden * 2);
            vc.conv_k_hist    = make_buf(8 * 3 * kKvDim * 2);
            vc.conv_v_hist    = make_buf(8 * 3 * kKvDim * 2);
            vc.conv_attn_hist = make_buf(8 * 3 * kHidden * 2);
            vc.conv_mlp_hist  = make_buf(8 * 3 * kHidden * 2);
        }

        size_t M = max_chunk;
        buf_tokens         = make_buf(M * sizeof(int32_t));
        buf_h              = make_buf(M * kHidden * 2);
        buf_prelude_h      = make_buf(M * kHidden * 2);
        buf_normed_res     = make_buf(M * kHidden * 4);
        buf_block_states   = make_buf(4 * M * kHidden * 4);
        buf_msg_bank_block = make_buf(1 * M * kHidden * 4);
        buf_msg_bank_part  = make_buf(M * kHidden * 4);
        buf_messages       = make_buf(M * 4 * kHidden * 4);
        buf_attn_in        = make_buf(M * 3 * kHidden * 4);
        buf_q_norm         = make_buf(M * kHidden * 2);
        buf_k_norm         = make_buf(M * kHidden * 2);
        buf_v_norm         = make_buf(M * kHidden * 2);
        buf_msg_cat        = make_buf(M * 2 * kHidden * 2);
        buf_msg_z          = make_buf(M * kGateRank * 4);
        buf_msg_y          = make_buf(M * kHidden * 4);
        buf_msg_cat_3x     = make_buf(8 * 3 * 2 * kHidden * 2);
        buf_msg_z_3x       = make_buf(8 * 3 * kGateRank * 2);
        buf_msg_y_3x       = make_buf(8 * 3 * kHidden * 4);
        buf_msg_part_ss    = make_buf(8 * 3 * 72 * 4);
        buf_router_logits  = make_buf(M * 2 * kNumExperts * 4);
        buf_qkvrg_out      = make_buf(8 * 8664 * 2);
        buf_k_all_out      = make_buf(8 * 1056 * 2);
        buf_v_all_out      = make_buf(8 * 1056 * 2);
        buf_q_raw          = make_buf(M * 3072 * 2);
        buf_r_raw          = make_buf(M * 384 * 2);
        buf_gate           = make_buf(M * 3072 * 2);
        buf_sinks          = make_buf(M * 24 * 2);
        buf_k_raw          = make_buf(M * 1024 * 2);
        buf_v_raw          = make_buf(M * 1024 * 2);
        buf_k_dyn          = make_buf(M * 32 * 2);
        buf_v_dyn          = make_buf(M * 32 * 2);
        buf_q_ready        = make_buf(M * 3072 * 2);
        buf_rel_bias       = make_buf(M * kNumHeads * kRelExtent * 2);
        buf_attn_out       = make_buf(M * 3072 * 2);
        buf_split_out      = make_buf(8 * kNumHeads * 32 * kHeadDim * 4);
        buf_split_ml       = make_buf(8 * kNumHeads * 32 * 2 * 4);
        buf_o_out          = make_buf(M * kHidden * 2);
        buf_res_f32        = make_buf(M * kHidden * 4);
        buf_mlp_in         = make_buf(M * kHidden * 4);
        buf_mlp_norm       = make_buf(M * kHidden * 2);
        buf_mlp_norm_f16   = make_buf(M * kHidden * 2);
        buf_top_idx        = make_buf(M * kTopK * 4);
        buf_top_w          = make_buf(M * kTopK * 4);
        buf_moe_act        = make_buf(M * kTopK * kInterDim * 2);
        buf_moe_out        = make_buf(M * kHidden * 2);
        buf_logits         = make_buf(kVocabUnpad * 4);
        buf_part_val       = make_buf(8 * 32768 * 4);
        buf_part_idx       = make_buf(8 * 32768 * 4);
        buf_out_tok        = make_buf(16 * 4);
        buf_unique_e       = make_buf(160 * 4);  // 0..63: q4_e, 64..127: q3_e, 128..143: q8_e
        buf_exp_count      = make_buf(128 * 4);  // 0..63: q4_cnt, 64..79: q8_cnt
        buf_exp_slots      = make_buf(640 * 4);  // 0..255: q4, 256..447: q3, 512..639: q8
        buf_num_unique     = make_buf(256);
        buf_moe_partial    = make_buf(std::max<size_t>(M, 8) * 8 * kHidden * 4);
        buf_pf_sorted_slots = make_buf(std::max<size_t>(M, 8) * kTopK * 4);
        buf_pf_tile_desc    = make_buf(768 * 16);
        buf_pf_ind_args     = make_buf(64);
        buf_splitk_elems    = std::max<size_t>(std::max<size_t>(M, 512) * 2048, size_t(3407872));
        buf_splitk_partial  = make_buf(buf_splitk_elems * 4);
        buf_mtp_hidden     = make_buf(M * 4 * kHidden * 2);
        buf_u1_e           = make_buf(128 * 4);
        buf_u1_slot        = make_buf(192 * 4);
        buf_mlp_norm_f32   = make_buf(8 * kHidden * 4);
        buf_moe_act_f32    = make_buf(8 * kTopK * kInterDim * 4);
        buf_lm_x_f16       = make_buf(8 * kHidden * 2);

        if (use_dflash2) {
            for (int i = 0; i < 5; ++i) {
                df2_caches[i].kv_cap = 2048u;
                df2_caches[i].kv_pos = 0;
            }
            size_t kv_all_bytes = size_t(5) * kNumKvHeads * 2048u * kHeadDim * 2;
            df2_k_cache_all  = make_buf(kv_all_bytes);
            df2_v_cache_all  = make_buf(kv_all_bytes);
            buf_df2_ctx_raw  = make_buf(M * kHidden * 2);
            buf_df2_ctx      = make_buf(M * kHidden * 2);
            buf_df2_kv_raw   = make_buf(M * 10240 * 2);
            buf_df2_res      = make_buf(8 * kHidden * 2);
            buf_df2_norm     = make_buf(8 * kHidden * 2);
            buf_df2_conv     = make_buf(8 * kHidden * 2);
            buf_df2_sub_out  = make_buf(8 * kHidden * 2);
            buf_df2_dyn      = make_buf(8 * 576 * 2);
            buf_df2_qkv      = make_buf(8 * 6144 * 2);
            buf_df2_q        = make_buf(8 * 32 * kHeadDim * 2);
            buf_df2_k        = make_buf(8 * kNumKvHeads * kHeadDim * 2);
            buf_df2_attn_out = make_buf(8 * 4096 * 2);
            buf_df2_part_out = make_buf(8 * 32 * 16 * kHeadDim * 4);
            buf_df2_part_ml  = make_buf(8 * 32 * 16 * 2 * 4);
            buf_df2_mlp_act  = make_buf(8 * 6912 * 2);
            buf_df2_x_f16    = make_buf(8 * kHidden * 2);
            buf_df2_cand_v   = make_buf(7 * 1001 * 16 * 4);
            buf_df2_cand_i   = make_buf(7 * 1001 * 16 * 4);
            buf_df2_top16_v  = make_buf(7 * 16 * 4);
            buf_df2_top16_i  = make_buf(7 * 16 * 4);
            buf_df2_h_proj   = make_buf(8 * 256 * 2);
            buf_df2_toks     = make_buf(8 * 4);
            buf_df2_conf     = make_buf(8 * 4);
        } else if (has_mtp) {
            for (int i = 0; i < 3; ++i) {
                DSparkCache& dc = dspark_caches[i];
                dc.is_local = (i == 0 || i == 2);
                dc.kv_cap   = dc.is_local ? kSwaCap : max_seq_len;
                dc.kv_pos   = 0;
                size_t kv_bytes = size_t(kNumKvHeads) * dc.kv_cap * kHeadDim * 2;
                dc.k_cache = make_buf(kv_bytes);
                dc.v_cache = make_buf(kv_bytes);
            }
            buf_mtp_last_hidden = make_buf(4 * kHidden * 2);
            buf_dspark_ctx      = make_buf(M * kHidden * 2);
            buf_dspark_kv_raw   = make_buf(M * 2048 * 2);
            buf_dspark_x        = make_buf(8 * kHidden * 2);
            buf_dspark_res      = make_buf(8 * kHidden * 2);
            buf_dspark_norm     = make_buf(8 * kHidden * 2);
            buf_dspark_qkv      = make_buf(8 * 5120 * 2);
            buf_dspark_q        = make_buf(8 * kNumHeads * kHeadDim * 2);
            buf_dspark_k        = make_buf(8 * kNumKvHeads * kHeadDim * 2);
            buf_dspark_attn_out = make_buf(8 * kQDim * 2);
            buf_dspark_mlp_act  = make_buf(8 * 9216 * 2);
            buf_dspark_f_rnn    = make_buf(kHidden * 2);
            buf_dspark_cand_v   = make_buf(7 * 4096 * 2);
            buf_dspark_cand_i   = make_buf(7 * 4096 * 4);
            buf_dspark_ctx_rnn  = make_buf(7 * 768 * 4);
            buf_dspark_state    = make_buf(256 * 2);
            buf_dspark_latent   = make_buf(256 * 2);
            buf_dspark_part_v   = make_buf(128 * 4);
            buf_dspark_part_t   = make_buf(128 * 4);
            buf_dspark_part_s   = make_buf(128 * 4);
            buf_dspark_toks     = make_buf(8 * 4);
            buf_dspark_conf     = make_buf(8 * 4);
            buf_dspark_x_f16    = make_buf(8 * kHidden * 2);
            buf_dspark_x_sum    = make_buf(7 * 72 * 4);
        }
    }

    void init_prefill_fp16_packed() {
        // Repack all 24 layers' w_qkvg_pf_f16 & w_o_pf_f16 -> Private tiled [N/64, K/32, 32, 64] (~1.6 ms total, 0 GB extra VRAM, saves 1.24 GB RSS!)
        std::vector<id<MTLBuffer>> old_refs;
        old_refs.reserve(kNumLayers * 2);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t k_blks_qkv = kHidden / 32u; // 72
        uint32_t k_blks_o   = kQDim   / 32u; // 96
        [enc setComputePipelineState:pso_pack_f16_row_64x32];
        for (uint32_t lid = 0; lid < kNumLayers; ++lid) {
            LayerWeights& L = layers[lid];
            if (L.w_qkvg_pf_f16) {
                id<MTLBuffer> pk = [dev newBufferWithLength:L.w_qkvg_pf_f16.length options:MTLResourceStorageModePrivate];
                if (pk) {
                    [enc setBuffer:L.w_qkvg_pf_f16 offset:0 atIndex:0];
                    [enc setBuffer:pk offset:0 atIndex:1];
                    [enc setBytes:&k_blks_qkv length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(8192u / 64u, k_blks_qkv, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    old_refs.push_back(L.w_qkvg_pf_f16);
                    L.w_qkvg_pf_f16 = pk;
                }
            }
            if (L.w_o_pf_f16) {
                id<MTLBuffer> pk = [dev newBufferWithLength:L.w_o_pf_f16.length options:MTLResourceStorageModePrivate];
                if (pk) {
                    [enc setBuffer:L.w_o_pf_f16 offset:0 atIndex:0];
                    [enc setBuffer:pk offset:0 atIndex:1];
                    [enc setBytes:&k_blks_o length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64u, k_blks_o, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    old_refs.push_back(L.w_o_pf_f16);
                    L.w_o_pf_f16 = pk;
                }
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // Pin all persistent model weight buffers in an MTLResidencySet (0 B extra VRAM!)
        // Prevents macOS iogpu.wired_collector from unwiring layers[0..5]/w_o during >1.3s prefills!
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
            desc.initialCapacity = 1024;
            NSError* rerr = nil;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:desc error:&rerr];
            if (rs) {
                auto pin = [&](id<MTLBuffer> b) { if (b) [rs addAllocation:b]; };
                pin(w_embed); pin(w_embed_norm); pin(w_final_norm); pin(w_out_query); pin(w_unembed);
                pin(buf_lut_nvfp4_c13); pin(buf_lut_e4m3_f32); pin(buf_lut_ue8m0_p8_h);
                for (uint32_t i = 0; i < 12; ++i) pin(w_msg_q[i]);
                for (uint32_t lid = 0; lid < kNumLayers; ++lid) {
                    const LayerWeights& L = layers[lid];
                    pin(L.w_qkvrg_all); pin(L.w_k_all); pin(L.w_v_all);
                    pin(L.w_qkvg_pf_f16); pin(L.w_o); pin(L.w_o_pf_f16);
                    pin(L.attn_norm); pin(L.q_in_norm); pin(L.k_in_norm); pin(L.v_in_norm);
                    pin(L.attn_res_q); pin(L.mlp_res_q); pin(L.mlp_norm);
                    pin(L.q_l2_scale); pin(L.rel_l2_scale); pin(L.rel_proj);
                    pin(L.k_sconv_w); pin(L.v_sconv_w); pin(L.attn_sconv_w); pin(L.mlp_sconv_w);
                    pin(L.router_w); pin(L.router_bias);
                    pin(L.w13_q); pin(L.w13_s); pin(L.w13_gs);
                    pin(L.w2_q);  pin(L.w2_s);  pin(L.w2_gs);
                    pin(L.ctrl_qkv_down_w); pin(L.ctrl_qkv_fg_w); pin(L.ctrl_mlp_fg_w);
                    for (int g = 0; g < 4; ++g) { pin(L.ctrl[g].down_w); pin(L.ctrl[g].forget_w); pin(L.ctrl[g].gain_w); }
                }
                if (use_dflash2) {
                    pin(df2_fc_q8); pin(df2_fc_sc); pin(df2_all_kv_q8); pin(df2_all_kv_sc);
                    pin(df2_hidden_norm); pin(df2_norm); pin(df2_k_norm_all);
                    pin(df2_sel_hproj); pin(df2_sel_pred_cb); pin(df2_sel_succ_cb);
                    pin(df2_k_cache_all); pin(df2_v_cache_all);
                    for (int i = 0; i < 5; ++i) {
                        const DFlash2LayerWeights& DL = df2_layers[i];
                        pin(DL.in_norm); pin(DL.post_norm); pin(DL.q_norm); pin(DL.k_norm);
                        pin(DL.attn_conv_base); pin(DL.attn_conv_kp); pin(DL.mlp_conv_base); pin(DL.mlp_conv_kp);
                        pin(DL.w_qkv_q8); pin(DL.w_qkv_sc); pin(DL.w_o_q8); pin(DL.w_o_sc);
                        pin(DL.w_gate_q8); pin(DL.w_gate_sc); pin(DL.w_up_q8); pin(DL.w_up_sc);
                        pin(DL.w_down_q8); pin(DL.w_down_sc);
                    }
                }
                for (uint32_t v = 0; v < kNumVisits; ++v) {
                    pin(caches[v].conv_k); pin(caches[v].conv_v);
                    pin(caches[v].conv_attn); pin(caches[v].conv_mlp);
                    if (!caches[v].is_full) { pin(caches[v].k_cache); pin(caches[v].v_cache); }
                }
                [rs commit];
                [rs requestResidency];
                [queue addResidencySet:rs];
                weight_residency_set = rs;
            }
        }
    }

    void reset_state() {
        seq_pos = 0;
        last_prefix_owner = nullptr;
        for (int i = 0; i < 3; ++i) dspark_caches[i].kv_pos = 0;
        for (int i = 0; i < 5; ++i) df2_caches[i].kv_pos = 0;
        for (int v = 0; v < int(kNumVisits); ++v) {
            std::memset(caches[v].conv_k.contents,    0, 3 * kKvDim * 2);
            std::memset(caches[v].conv_v.contents,    0, 3 * kKvDim * 2);
            std::memset(caches[v].conv_attn.contents, 0, 3 * kHidden * 2);
            std::memset(caches[v].conv_mlp.contents,  0, 3 * kHidden * 2);
        }
    }

    // ---- Encoding Helpers (all inside ONE MTLComputeCommandEncoder!) ----

    void enc_gemm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X, size_t x_off,
        id<MTLBuffer> W, size_t w_off,
        id<MTLBuffer> Y_bf16, size_t y_bf16_off,
        id<MTLBuffer> Y_f32, size_t y_f32_off,
        uint32_t M, uint32_t N, uint32_t K, bool out_is_f32
    ) {
        GemmParams p{M, N, K, out_is_f32 ? 1u : 0u};
        id<MTLBuffer> dummy = out_is_f32 ? Y_f32 : Y_bf16;
        if (M == 1) {
            [enc setComputePipelineState:pso_bf16_gemv_m1];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
            [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            uint32_t ntg = (N + 7) / 8;
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 8) {
            [enc setComputePipelineState:pso_bf16_gemm_small];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
            [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            uint32_t ntg = (N + 3) / 4;
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M > 8 && (K % 32 == 0)) {
            uint32_t sk = 1;
            if (K >= 1024 && N < 3072) {
                if (N == 2304 && K == 3072)      sk = (M < 256) ? 2u : 1u;
                else if (N == 1024)              sk = (M <= 32) ? 4u : ((M <= 512) ? 2u : 1u);
                else if (N == 384)               sk = (M <= 32) ? 16u : ((M <= 64) ? 8u : ((M <= 128) ? 4u : ((M <= 2048) ? 2u : 1u)));
                else if (N == 128)               sk = (M <= 64) ? 32u : ((M <= 128) ? 16u : ((M <= 192) ? 8u : ((M <= 384) ? 4u : ((M <= 2048) ? 2u : 1u))));
                else if (N <= 64)                sk = (M <= 256) ? 32u : ((M <= 512) ? 16u : 4u);
            }
            if (sk > 1 && size_t(sk) * size_t(M) * size_t(N) <= buf_splitk_elems) {
                uint32_t k_stride = ((K / sk) / 16u) * 16u;
                GemmSkParams sp{M, N, K, out_is_f32 ? 1u : 0u, sk, k_stride};
                [enc setComputePipelineState:pso_bf16_gemm_pf_h16_sk];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:buf_splitk_partial offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, sk)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_bf16_gemm_sk_reduce];
                [enc setBuffer:buf_splitk_partial offset:0 atIndex:0];
                [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:1];
                [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                size_t mn4 = (size_t(M) * size_t(N)) >> 2;
                [enc dispatchThreads:MTLSizeMake(mn4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(mn4, 256), 1, 1)];
            } else if (N <= 128) {
                [enc setComputePipelineState:pso_bf16_gemm_pf_16x32];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
                [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 15) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (M >= 128) {
                [enc setComputePipelineState:pso_bf16_gemm_pf_64x64_f16];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
                [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_bf16_gemm_pf_h16];
                [enc setBuffer:X offset:x_off atIndex:0];
                [enc setBuffer:W offset:w_off atIndex:1];
                [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
                [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:pso_bf16_gemm_tiled];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
            [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_extract(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> src, id<MTLBuffer> dst,
        uint32_t M, uint32_t src_stride, uint32_t src_col_off, uint32_t dst_cols
    ) {
        [enc setComputePipelineState:pso_extract_bf16];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&M length:4 atIndex:2];
        [enc setBytes:&src_stride length:4 atIndex:3];
        [enc setBytes:&src_col_off length:4 atIndex:4];
        [enc setBytes:&dst_cols length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(dst_cols, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(dst_cols, 256), 1, 1)];
    }

    void enc_msg_gate_and_norm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, uint32_t x_stride_vecs, uint32_t x_vec_idx,
        uint32_t msg_vec_idx,
        const MessageGateWeights& mw,
        id<MTLBuffer> ln_w,
        id<MTLBuffer> out_bf16,
        uint32_t M
    ) {
        uint32_t D = kHidden;
        float eps = kRmsEps;
        [enc setComputePipelineState:pso_msg_prep];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:buf_messages offset:0 atIndex:1];
        [enc setBuffer:buf_msg_cat offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&x_stride_vecs length:4 atIndex:4];
        [enc setBytes:&x_vec_idx length:4 atIndex:5];
        [enc setBytes:&msg_vec_idx length:4 atIndex:6];
        [enc setBytes:&eps length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

        enc_gemm(enc, buf_msg_cat, 0, mw.down_w, 0, buf_msg_z, 0, nil, 0, M, kGateRank, 2 * kHidden, false);

        if (M > 8) {
            MsgApplyPfParams mp{M, D, x_stride_vecs, x_vec_idx, msg_vec_idx};
            [enc setComputePipelineState:pso_msg_apply_pf_h16];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:buf_messages offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z offset:0 atIndex:2];
            [enc setBuffer:mw.forget_w offset:0 atIndex:3];
            [enc setBuffer:mw.gain_w offset:0 atIndex:4];
            [enc setBuffer:buf_msg_y offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_rmsnorm_f32_bf16_reg576];
            [enc setBuffer:buf_msg_y offset:0 atIndex:0];
            [enc setBuffer:ln_w offset:0 atIndex:1];
            [enc setBuffer:out_bf16 offset:0 atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_msg_apply_fast];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:buf_messages offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z offset:0 atIndex:2];
            [enc setBuffer:mw.forget_w offset:0 atIndex:3];
            [enc setBuffer:mw.gain_w offset:0 atIndex:4];
            [enc setBuffer:buf_msg_y offset:0 atIndex:5];
            [enc setBytes:&D length:4 atIndex:6];
            [enc setBytes:&x_stride_vecs length:4 atIndex:7];
            [enc setBytes:&x_vec_idx length:4 atIndex:8];
            [enc setBytes:&msg_vec_idx length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(kHidden / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_rmsnorm_f32_bf16];
            [enc setBuffer:buf_msg_y offset:0 atIndex:0];
            [enc setBuffer:ln_w offset:0 atIndex:1];
            [enc setBuffer:out_bf16 offset:0 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
        }
    }

    struct PendingSkReduce {
        size_t        partial_byte_off;
        id<MTLBuffer> Y_bf16;
        size_t        y_bf16_off;
        id<MTLBuffer> Y_f32;
        size_t        y_f32_off;
        GemmSkParams  sp;
    };

    void enc_gemm_flush_sk(
        id<MTLComputeCommandEncoder> enc,
        std::vector<PendingSkReduce>& pending,
        size_t& sk_cursor
    ) {
        if (pending.empty()) return;
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pso_bf16_gemm_sk_reduce];
        for (const auto& r : pending) {
            id<MTLBuffer> dummy = r.sp.out_is_f32 ? r.Y_f32 : r.Y_bf16;
            [enc setBuffer:buf_splitk_partial offset:r.partial_byte_off atIndex:0];
            [enc setBuffer:(r.Y_bf16 ? r.Y_bf16 : dummy) offset:(r.Y_bf16 ? r.y_bf16_off : 0) atIndex:1];
            [enc setBuffer:(r.Y_f32  ? r.Y_f32  : dummy) offset:(r.Y_f32  ? r.y_f32_off  : 0) atIndex:2];
            [enc setBytes:&r.sp length:sizeof(r.sp) atIndex:3];
            size_t mn4 = (size_t(r.sp.M) * size_t(r.sp.N)) >> 2;
            [enc dispatchThreads:MTLSizeMake(mn4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(mn4, 256), 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        pending.clear();
        sk_cursor = 0;
    }

    // Concurrent-safe prefill GEMM (M > 8, K % 32 == 0): exact same sk as enc_gemm,
    // using disjoint offsets in buf_splitk_partial + deferred reduce for 0-ULP parity!
    void enc_gemm_conc_stage1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X, size_t x_off,
        id<MTLBuffer> W, size_t w_off,
        id<MTLBuffer> Y_bf16, size_t y_bf16_off,
        id<MTLBuffer> Y_f32, size_t y_f32_off,
        uint32_t M, uint32_t N, uint32_t K, bool out_is_f32,
        size_t& sk_cursor,
        std::vector<PendingSkReduce>& pending
    ) {
        GemmParams p{M, N, K, out_is_f32 ? 1u : 0u};
        id<MTLBuffer> dummy = out_is_f32 ? Y_f32 : Y_bf16;
        uint32_t sk = 1;
        if (K >= 1024 && N < 3072) {
            if (N == 2304 && K == 3072)      sk = (M < 256) ? 2u : 1u;
            else if (N == 1024)              sk = (M <= 32) ? 4u : ((M <= 512) ? 2u : 1u);
            else if (N == 384)               sk = (M <= 32) ? 16u : ((M <= 64) ? 8u : ((M <= 128) ? 4u : ((M <= 2048) ? 2u : 1u)));
            else if (N == 128)               sk = (M <= 64) ? 32u : ((M <= 128) ? 16u : ((M <= 192) ? 8u : ((M <= 384) ? 4u : ((M <= 2048) ? 2u : 1u))));
            else if (N <= 64)                sk = (M <= 256) ? 32u : ((M <= 512) ? 16u : 4u);
        }
        size_t need = (sk > 1) ? ((size_t(sk) * size_t(M) * size_t(N) + 63u) & ~size_t(63u)) : 0u;
        if (sk > 1 && need <= buf_splitk_elems) {
            if (sk_cursor + need > buf_splitk_elems) {
                enc_gemm_flush_sk(enc, pending, sk_cursor);
            }
            uint32_t k_stride = ((K / sk) / 16u) * 16u;
            GemmSkParams sp{M, N, K, out_is_f32 ? 1u : 0u, sk, k_stride};
            [enc setComputePipelineState:pso_bf16_gemm_pf_h16_sk];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:buf_splitk_partial offset:(sk_cursor * 4u) atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            pending.push_back(PendingSkReduce{sk_cursor * 4u, Y_bf16, y_bf16_off, Y_f32, y_f32_off, sp});
            sk_cursor += need;
        } else if (N <= 128) {
            [enc setComputePipelineState:pso_bf16_gemm_pf_16x32];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
            [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 15) / 16, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (M >= 128) {
            [enc setComputePipelineState:pso_bf16_gemm_pf_64x64_f16];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
            [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_bf16_gemm_pf_h16];
            [enc setBuffer:X offset:x_off atIndex:0];
            [enc setBuffer:W offset:w_off atIndex:1];
            [enc setBuffer:(Y_bf16 ? Y_bf16 : dummy) offset:(Y_bf16 ? y_bf16_off : 0) atIndex:2];
            [enc setBuffer:(Y_f32  ? Y_f32  : dummy) offset:(Y_f32  ? y_f32_off  : 0) atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    struct QkvScatterPfParams {
        uint32_t M;
        uint32_t is_full;
    };

    void enc_qkv_scatter_pf(
        id<MTLComputeCommandEncoder> enc,
        const LayerWeights& L,
        bool has_messages,
        uint32_t M,
        size_t& sk_cursor,
        std::vector<PendingSkReduce>& pending_sk
    ) {
        const bool sep_kv = (L.full || has_messages);
        const size_t x_bytes = size_t(M) * kHidden * 2u;
        const uint32_t nu8 = M * (kHidden / 8u);

        // P7b: Convert X_q (and X_k, X_v if separate) -> FP16*128 in dead buf_moe_act (~0.015ms),
        // barrier ONLY for the tiny cast, then run f16_qkv_scatter AND narrow-N Split-K 100% CONCURRENTLY!
        [enc setComputePipelineState:pso_bf16_to_f16_vec8_s128];
        [enc setBuffer:buf_q_norm offset:0 atIndex:0];
        [enc setBuffer:buf_moe_act offset:0 atIndex:1];
        [enc setBytes:&nu8 length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(nu8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (sep_kv) {
            [enc setBuffer:buf_k_norm offset:0 atIndex:0];
            [enc setBuffer:buf_moe_act offset:x_bytes atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nu8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBuffer:buf_v_norm offset:0 atIndex:0];
            [enc setBuffer:buf_moe_act offset:2u * x_bytes atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nu8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        QkvScatterPfParams qp{M, L.full ? 1u : 0u};
        [enc setComputePipelineState:pso_f16_gemm_qkv_scatter_64x64_pk];
        [enc setBuffer:buf_moe_act offset:0 atIndex:0];
        [enc setBuffer:buf_moe_act offset:(sep_kv ? x_bytes : 0) atIndex:1];
        [enc setBuffer:buf_moe_act offset:(sep_kv ? 2u * x_bytes : 0) atIndex:2];
        [enc setBuffer:L.w_qkvg_pf_f16 offset:0 atIndex:3];
        [enc setBuffer:buf_q_raw offset:0 atIndex:4];
        [enc setBuffer:buf_gate  offset:0 atIndex:5];
        [enc setBuffer:buf_k_raw offset:0 atIndex:6];
        [enc setBuffer:buf_v_raw offset:0 atIndex:7];
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(128u, (M + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        // Concurrent narrow-N R (384), Sink (24), and full-layer k_dyn/v_dyn (32) with exact Split-K!
        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 3072 * kHidden * 2, buf_r_raw, 0, nil, 0, M, 384, kHidden, false, sk_cursor, pending_sk);
        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 6528 * kHidden * 2, buf_sinks, 0, nil, 0, M,  24, kHidden, false, sk_cursor, pending_sk);
        if (L.full) {
            enc_gemm_conc_stage1(enc, buf_k_norm, 0, L.w_k_all, 1024 * kHidden * 2, buf_k_dyn, 0, nil, 0, M, 32, kHidden, false, sk_cursor, pending_sk);
            enc_gemm_conc_stage1(enc, buf_v_norm, 0, L.w_v_all, 1024 * kHidden * 2, buf_v_dyn, 0, nil, 0, M, 32, kHidden, false, sk_cursor, pending_sk);
        }
    }

    // P5b: Concurrent 3x Attention MessageGate (down_w -> msg_apply_pf_h16 -> rmsnorm_part_ss)
    // Expects enc to be MTLDispatchTypeConcurrent and cat_3x planar [3, M, 4608] BF16 at buf_moe_partial[0]!
    void enc_msg_attn_3x_pf(
        id<MTLComputeCommandEncoder> enc,
        const LayerWeights& L,
        uint32_t M,
        size_t& sk_cursor,
        std::vector<PendingSkReduce>& pending_sk
    ) {
        const size_t cat_stride = size_t(M) * 2u * kHidden * 2u; // M * 9216 (256B aligned!)
        const size_t y_base     = 3u * cat_stride;
        const size_t y_stride   = size_t(M) * kHidden * 4u;      // M * 9216 (256B aligned!)
        const size_t z_base     = y_base + 3u * y_stride;
        const size_t z_stride   = (size_t(M) * kGateRank * 2u + 255u) & ~size_t(255u);

        for (uint32_t g = 0; g < 3u; ++g) {
            enc_gemm_conc_stage1(enc, buf_moe_partial, g * cat_stride, L.ctrl[g].down_w, 0,
                                 buf_moe_partial, z_base + g * z_stride, nil, 0,
                                 M, kGateRank, 2u * kHidden, false, sk_cursor, pending_sk);
        }
        if (!pending_sk.empty()) enc_gemm_flush_sk(enc, pending_sk, sk_cursor);
        else [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t x_stride = L.full ? 3u : 1u;
        [enc setComputePipelineState:pso_msg_apply_pf_h16];
        for (uint32_t g = 0; g < 3u; ++g) {
            MsgApplyPfParams mp{M, kHidden, x_stride, L.full ? g : 0u, g};
            [enc setBuffer:buf_attn_in offset:0 atIndex:0];
            [enc setBuffer:buf_messages offset:0 atIndex:1];
            [enc setBuffer:buf_moe_partial offset:(z_base + g * z_stride) atIndex:2];
            [enc setBuffer:L.ctrl[g].forget_w offset:0 atIndex:3];
            [enc setBuffer:L.ctrl[g].gain_w offset:0 atIndex:4];
            [enc setBuffer:buf_moe_partial offset:(y_base + g * y_stride) atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        float eps = kRmsEps;
        id<MTLBuffer> lns[3]  = { L.full ? L.q_in_norm : L.attn_norm,
                                  L.full ? L.k_in_norm : L.attn_norm,
                                  L.full ? L.v_in_norm : L.attn_norm };
        id<MTLBuffer> dsts[3] = { buf_q_norm, buf_k_norm, buf_v_norm };
        [enc setComputePipelineState:pso_rmsnorm_f32_bf16_reg576];
        for (uint32_t g = 0; g < 3u; ++g) {
            [enc setBuffer:buf_moe_partial offset:(y_base + g * y_stride) atIndex:0];
            [enc setBuffer:lns[g] offset:0 atIndex:1];
            [enc setBuffer:dsts[g] offset:0 atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void enc_layer(
        id<MTLCommandBuffer> cb,
        id<MTLComputeCommandEncoder> __strong & enc,
        int lid, int visit_idx, uint32_t M, uint32_t pos_start,
        uint32_t& num_blocks, bool has_messages
    ) {
        const LayerWeights& L = layers[lid];
        VisitCache& vc = caches[visit_idx];
        uint32_t D = kHidden;
        float eps = kRmsEps;

        // 1 & 2. Attention Input: Super-Fused Entry when M==1 OR M > 8!
        bool in_conc_enc = false;
        size_t sk_cursor = 0;
        std::vector<PendingSkReduce> pending_sk;
        if (M == 1 && !has_messages) {
            uint32_t K_in = (lid == 0) ? 0u : num_blocks;
            uint32_t Q_in = L.full ? 3u : 1u;
            SuperEntryParams sep{K_in, Q_in, kHidden, max_chunk, L.block_boundary ? 1u : 0u, kDepthScale, kRmsEps};
            id<MTLBuffer> wn0 = L.full ? L.q_in_norm : L.attn_norm;
            id<MTLBuffer> wn1 = L.full ? L.k_in_norm : L.attn_norm;
            id<MTLBuffer> wn2 = L.full ? L.v_in_norm : L.attn_norm;
            [enc setComputePipelineState:pso_super_attn_entry_288];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:buf_block_states offset:0 atIndex:1];
            [enc setBuffer:(L.attn_res_q ? L.attn_res_q : buf_h) offset:0 atIndex:2];
            [enc setBuffer:wn0 offset:0 atIndex:3];
            [enc setBuffer:wn1 offset:0 atIndex:4];
            [enc setBuffer:wn2 offset:0 atIndex:5];
            [enc setBuffer:buf_q_norm offset:0 atIndex:6];
            [enc setBuffer:buf_k_norm offset:0 atIndex:7];
            [enc setBuffer:buf_v_norm offset:0 atIndex:8];
            [enc setBytes:&sep length:sizeof(sep) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
        } else if (M == 1 && has_messages) {
            // Sprint 2 E2b: 15 serial dispatches -> 3 dispatches (+ RMSNorm fused into QKV GEMV!)
            uint32_t Q_in = L.full ? 3u : 1u;
            SuperEntryParams sep{num_blocks, Q_in, kHidden, max_chunk, L.block_boundary ? 1u : 0u, kDepthScale, kRmsEps};
            [enc setComputePipelineState:pso_super_msg_attn_entry_288];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:buf_block_states offset:0 atIndex:1];
            [enc setBuffer:L.attn_res_q offset:0 atIndex:2];
            [enc setBuffer:buf_msg_bank_block offset:0 atIndex:3];
            [enc setBuffer:buf_msg_bank_part offset:0 atIndex:4];
            [enc setBuffer:w_msg_q[lid - 6] offset:0 atIndex:5];
            [enc setBuffer:buf_attn_in offset:0 atIndex:6];
            [enc setBuffer:buf_messages offset:0 atIndex:7];
            [enc setBuffer:buf_msg_cat_3x offset:0 atIndex:8];
            [enc setBytes:&sep length:sizeof(sep) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

            [enc setComputePipelineState:pso_batched_msg_down_3x];
            [enc setBuffer:buf_msg_cat_3x offset:0 atIndex:0];
            [enc setBuffer:L.ctrl_qkv_down_w offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z_3x offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(96, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_batched_msg_apply_3x];
            [enc setBuffer:buf_attn_in offset:0 atIndex:0];
            [enc setBuffer:buf_messages offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z_3x offset:0 atIndex:2];
            [enc setBuffer:L.ctrl_qkv_fg_w offset:0 atIndex:3];
            [enc setBuffer:buf_msg_y_3x offset:0 atIndex:4];
            [enc setBuffer:buf_msg_part_ss offset:0 atIndex:5];
            [enc setBytes:&Q_in length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(36, 3, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M > 8) {
            // P5b: 0-ULP Bit-Exact Register-Resident TG=576 Prefill Entry + Concurrent 3x MessageGates!
            if (lid == 0) {
                [enc setComputePipelineState:pso_attn_lid0_entry_pf_576];
                [enc setBuffer:buf_h offset:0 atIndex:0];
                [enc setBuffer:buf_block_states offset:0 atIndex:1];
                [enc setBuffer:L.attn_norm offset:0 atIndex:2];
                [enc setBuffer:buf_q_norm offset:0 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
            } else {
                id<MTLBuffer> norm_res_dst = L.block_boundary ? buf_block_states : buf_normed_res;
                size_t norm_res_off = L.block_boundary ? (size_t(num_blocks) * max_chunk * kHidden * 4) : 0;
                [enc setComputePipelineState:pso_unweighted_bf16_f32_reg576];
                [enc setBuffer:buf_h offset:0 atIndex:0];
                [enc setBuffer:norm_res_dst offset:norm_res_off atIndex:1];
                [enc setBytes:&eps length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                uint32_t Q = L.full ? 3u : 1u;
                DepthAttnParams dp{num_blocks, Q, kHidden, max_chunk, 0, kDepthScale};
                [enc setComputePipelineState:(Q == 1u ? pso_depth_attn_pf_q1[num_blocks] : pso_depth_attn_pf_q3[num_blocks])];
                [enc setBuffer:buf_block_states offset:0 atIndex:0];
                [enc setBuffer:norm_res_dst offset:norm_res_off atIndex:1];
                [enc setBuffer:L.attn_res_q offset:0 atIndex:2];
                [enc setBuffer:buf_attn_in offset:0 atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                if (!has_messages) {
                    if (!L.full) {
                        [enc setComputePipelineState:pso_rmsnorm_f32_bf16_reg576];
                        [enc setBuffer:buf_attn_in offset:0 atIndex:0];
                        [enc setBuffer:L.attn_norm offset:0 atIndex:1];
                        [enc setBuffer:buf_q_norm offset:0 atIndex:2];
                        [enc setBytes:&eps length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_rmsnorm_f32_bf16_3x_reg576];
                        [enc setBuffer:buf_attn_in offset:0 atIndex:0];
                        [enc setBuffer:L.q_in_norm offset:0 atIndex:1];
                        [enc setBuffer:L.k_in_norm offset:0 atIndex:2];
                        [enc setBuffer:L.v_in_norm offset:0 atIndex:3];
                        [enc setBuffer:buf_q_norm offset:0 atIndex:4];
                        [enc setBuffer:buf_k_norm offset:0 atIndex:5];
                        [enc setBuffer:buf_v_norm offset:0 atIndex:6];
                        [enc setBytes:&eps length:4 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                    }
                } else {
                    [enc setComputePipelineState:pso_msg_prep_3x_pf_576];
                    [enc setBuffer:buf_attn_in offset:0 atIndex:0];
                    [enc setBuffer:buf_messages offset:0 atIndex:1];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:2];
                    [enc setBytes:&Q length:4 atIndex:3];
                    [enc setBytes:&M length:4 atIndex:4];
                    [enc setBytes:&eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                    [enc endEncoding];
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    in_conc_enc = true;
                    pending_sk.reserve(6);
                    enc_msg_attn_3x_pf(enc, L, M, sk_cursor, pending_sk);
                }
            }
        } else {
            // 1. normed_residual = unweighted_rms_norm(buf_h) -> FP32
            id<MTLBuffer> norm_res_dst = L.block_boundary ? buf_block_states : buf_normed_res;
            size_t norm_res_off = L.block_boundary ? (size_t(num_blocks) * max_chunk * kHidden * 4) : 0;
            [enc setComputePipelineState:pso_unweighted_bf16_f32];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:norm_res_dst offset:norm_res_off atIndex:1];
            [enc setBytes:&D length:4 atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

            // 2. Attention Input DepthAttention + MessageGates + Input LayerNorms
            if (lid == 0) {
                [enc setComputePipelineState:pso_rmsnorm_bf16_bf16];
                [enc setBuffer:buf_h offset:0 atIndex:0];
                [enc setBuffer:L.attn_norm offset:0 atIndex:1];
                [enc setBuffer:buf_q_norm offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
            } else {
                uint32_t Q = L.full ? 3u : 1u;
                DepthAttnParams dp{num_blocks, Q, kHidden, max_chunk, 0, kDepthScale};
                [enc setComputePipelineState:(Q == 1u ? pso_depth_attn_pf_q1[num_blocks] : pso_depth_attn_pf_q3[num_blocks])];
                [enc setBuffer:buf_block_states offset:0 atIndex:0];
                [enc setBuffer:norm_res_dst offset:norm_res_off atIndex:1];
                [enc setBuffer:L.attn_res_q offset:0 atIndex:2];
                [enc setBuffer:buf_attn_in offset:0 atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                if (!L.full) {
                    if (!has_messages) {
                        [enc setComputePipelineState:pso_rmsnorm_f32_bf16];
                        [enc setBuffer:buf_attn_in offset:0 atIndex:0];
                        [enc setBuffer:L.attn_norm offset:0 atIndex:1];
                        [enc setBuffer:buf_q_norm offset:0 atIndex:2];
                        [enc setBytes:&D length:4 atIndex:3];
                        [enc setBytes:&eps length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                    } else {
                        enc_msg_gate_and_norm(enc, buf_attn_in, 1, 0, 0, L.ctrl[0], L.attn_norm, buf_q_norm, M);
                        enc_msg_gate_and_norm(enc, buf_attn_in, 1, 0, 1, L.ctrl[1], L.attn_norm, buf_k_norm, M);
                        enc_msg_gate_and_norm(enc, buf_attn_in, 1, 0, 2, L.ctrl[2], L.attn_norm, buf_v_norm, M);
                    }
                } else {
                    if (!has_messages) {
                        id<MTLBuffer> norms[3] = {L.q_in_norm, L.k_in_norm, L.v_in_norm};
                        id<MTLBuffer> dsts[3]  = {buf_q_norm, buf_k_norm, buf_v_norm};
                        for (int q = 0; q < 3; ++q) {
                            enc_extract(enc, buf_attn_in, buf_mlp_in, M, 3 * 2 * kHidden, q * 2 * kHidden, 2 * kHidden);
                            [enc setComputePipelineState:pso_rmsnorm_f32_bf16];
                            [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
                            [enc setBuffer:norms[q] offset:0 atIndex:1];
                            [enc setBuffer:dsts[q] offset:0 atIndex:2];
                            [enc setBytes:&D length:4 atIndex:3];
                            [enc setBytes:&eps length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                        }
                    } else {
                        enc_msg_gate_and_norm(enc, buf_attn_in, 3, 0, 0, L.ctrl[0], L.q_in_norm, buf_q_norm, M);
                        enc_msg_gate_and_norm(enc, buf_attn_in, 3, 1, 1, L.ctrl[1], L.k_in_norm, buf_k_norm, M);
                        enc_msg_gate_and_norm(enc, buf_attn_in, 3, 2, 2, L.ctrl[2], L.v_in_norm, buf_v_norm, M);
                    }
                }
            }
        }

        // 3. Attention Linear Projections (Fused!)
        id<MTLBuffer> q_raw_buf = nil, r_raw_buf = nil, gate_buf = nil, sink_buf = nil;
        id<MTLBuffer> k_raw_buf = nil, v_raw_buf = nil, k_dyn_buf = nil, v_dyn_buf = nil;
        size_t q_raw_off = 0, r_raw_off = 0, gate_off = 0, sink_off = 0;
        size_t k_raw_off = 0, v_raw_off = 0, k_dyn_off = 0, v_dyn_off = 0;

        if (M == 1) {
            if (!L.full && !has_messages) {
                enc_gemm(enc, buf_q_norm, 0, L.w_qkvrg_all, 0, buf_qkvrg_out, 0, nil, 0, 1, 8600, kHidden, false);
            } else if (has_messages) {
                // FUSED RMSNorm (from msg_apply y_3x + part_ss_3x) + 3-input QKV GEMV in ONE dispatch!
                uint32_t n_kv = L.full ? 1056u : 1024u;
                Qkv3Params qp{6552u, n_kv, kHidden};
                id<MTLBuffer> wn0 = L.full ? L.q_in_norm : L.attn_norm;
                id<MTLBuffer> wn1 = L.full ? L.k_in_norm : L.attn_norm;
                id<MTLBuffer> wn2 = L.full ? L.v_in_norm : L.attn_norm;
                [enc setComputePipelineState:pso_bf16_gemv_qkv_3in_normed];
                [enc setBuffer:buf_msg_y_3x offset:0 atIndex:0];
                [enc setBuffer:buf_msg_part_ss offset:0 atIndex:1];
                [enc setBuffer:wn0 offset:0 atIndex:2];
                [enc setBuffer:wn1 offset:0 atIndex:3];
                [enc setBuffer:wn2 offset:0 atIndex:4];
                [enc setBuffer:L.w_qkvrg_all offset:0 atIndex:5];
                if (!L.full) {
                    [enc setBuffer:L.w_qkvrg_all offset:6552 * kHidden * 2 atIndex:6];
                    [enc setBuffer:L.w_qkvrg_all offset:7576 * kHidden * 2 atIndex:7];
                } else {
                    [enc setBuffer:L.w_k_all offset:0 atIndex:6];
                    [enc setBuffer:L.w_v_all offset:0 atIndex:7];
                }
                [enc setBuffer:buf_qkvrg_out offset:0 atIndex:8];
                [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                uint32_t ntg = (6552u + 2u * n_kv + 7u) / 8u;
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                // Full-layer non-message visit: ONE SINGLE FUSED 3-INPUT QKV GEMV DISPATCH
                uint32_t n_kv = 1056u;
                Qkv3Params qp{6552u, n_kv, kHidden};
                [enc setComputePipelineState:pso_bf16_gemv_qkv_3in];
                [enc setBuffer:buf_q_norm offset:0 atIndex:0];
                [enc setBuffer:buf_k_norm offset:0 atIndex:1];
                [enc setBuffer:buf_v_norm offset:0 atIndex:2];
                [enc setBuffer:L.w_qkvrg_all offset:0 atIndex:3];
                [enc setBuffer:L.w_k_all offset:0 atIndex:4];
                [enc setBuffer:L.w_v_all offset:0 atIndex:5];
                [enc setBuffer:buf_qkvrg_out offset:0 atIndex:6];
                [enc setBytes:&qp length:sizeof(qp) atIndex:7];
                uint32_t ntg = (6552u + 2u * n_kv + 7u) / 8u;
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gate_buf = buf_qkvrg_out; gate_off = 3456 * 2;
            sink_buf = buf_qkvrg_out; sink_off = 6528 * 2;

            // 4 & 5. SUPER-FUSED K_sconv + V_sconv + Q_rel_prep in ONE 40-TG launch!
            SuperKvQRelParams skp{pos_start, vc.kv_cap, L.full ? 1u : 0u, L.full ? 1056u : 1024u,
                                  kQkClip, kRelClip, kLogFloor, kLogAlpha, kRmsEps};
            [enc setComputePipelineState:pso_super_kv_q_rel];
            [enc setBuffer:buf_qkvrg_out offset:0 atIndex:0];
            [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
            [enc setBuffer:L.v_sconv_w offset:0 atIndex:2];
            [enc setBuffer:vc.conv_k offset:0 atIndex:3];
            [enc setBuffer:vc.conv_v offset:0 atIndex:4];
            [enc setBuffer:vc.k_cache offset:0 atIndex:5];
            [enc setBuffer:vc.v_cache offset:0 atIndex:6];
            [enc setBuffer:L.q_l2_scale offset:0 atIndex:7];
            [enc setBuffer:L.rel_l2_scale offset:0 atIndex:8];
            [enc setBuffer:L.rel_proj offset:0 atIndex:9];
            [enc setBuffer:buf_q_ready offset:0 atIndex:10];
            [enc setBuffer:buf_rel_bias offset:0 atIndex:11];
            [enc setBytes:&skp length:sizeof(skp) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            // R6.23: Concurrent Prefill Burst 1 (QKV GEMMs -> SK reduce -> KV_SConv+QRel -> Tail3+FlashAttn)
            // Uses exact same split-K factors via disjoint buf_splitk_partial slices -> 0-ULP exact!
            const bool conc_pf = (M > 8);
            if (conc_pf && !in_conc_enc) {
                [enc endEncoding];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                pending_sk.reserve(6);
            }
            if (M >= 128) {
                enc_qkv_scatter_pf(enc, L, has_messages, M, sk_cursor, pending_sk);
                q_raw_buf = buf_q_raw; r_raw_buf = buf_r_raw; gate_buf = buf_gate; sink_buf = buf_sinks;
                k_raw_buf = buf_k_raw; v_raw_buf = buf_v_raw; k_dyn_buf = buf_k_dyn; v_dyn_buf = buf_v_dyn;
            } else if (!L.full) {
                if (!has_messages) {
                    if (M <= 8) {
                        enc_gemm(enc, buf_q_norm, 0, L.w_qkvrg_all, 0, buf_qkvrg_out, 0, nil, 0, M, 8600, kHidden, false);
                        enc_extract(enc, buf_qkvrg_out, buf_q_raw, M, 8600, 0,    3072);
                        enc_extract(enc, buf_qkvrg_out, buf_r_raw, M, 8600, 3072,  384);
                        enc_extract(enc, buf_qkvrg_out, buf_gate,  M, 8600, 3456, 3072);
                        enc_extract(enc, buf_qkvrg_out, buf_sinks, M, 8600, 6528,   24);
                        enc_extract(enc, buf_qkvrg_out, buf_k_raw, M, 8600, 6552, 1024);
                        enc_extract(enc, buf_qkvrg_out, buf_v_raw, M, 8600, 7576, 1024);
                    } else {
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 0    * kHidden * 2, buf_q_raw, 0, nil, 0, M, 3072, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 3072 * kHidden * 2, buf_r_raw, 0, nil, 0, M,  384, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 3456 * kHidden * 2, buf_gate,  0, nil, 0, M, 3072, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 6528 * kHidden * 2, buf_sinks, 0, nil, 0, M,   24, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 6552 * kHidden * 2, buf_k_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 7576 * kHidden * 2, buf_v_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, pending_sk);
                    }
                    q_raw_buf = buf_q_raw; r_raw_buf = buf_r_raw; gate_buf = buf_gate;
                    sink_buf = buf_sinks; k_raw_buf = buf_k_raw; v_raw_buf = buf_v_raw;
                } else {
                    if (M <= 8) {
                        enc_gemm(enc, buf_k_norm, 0, L.w_qkvrg_all, 6552 * kHidden * 2, buf_k_raw, 0, nil, 0, M, 1024, kHidden, false);
                        enc_gemm(enc, buf_v_norm, 0, L.w_qkvrg_all, 7576 * kHidden * 2, buf_v_raw, 0, nil, 0, M, 1024, kHidden, false);
                        enc_gemm(enc, buf_q_norm, 0, L.w_qkvrg_all, 0, buf_qkvrg_out, 0, nil, 0, M, 6552, kHidden, false);
                        enc_extract(enc, buf_qkvrg_out, buf_q_raw, M, 6552, 0,    3072);
                        enc_extract(enc, buf_qkvrg_out, buf_r_raw, M, 6552, 3072,  384);
                        enc_extract(enc, buf_qkvrg_out, buf_gate,  M, 6552, 3456, 3072);
                        enc_extract(enc, buf_qkvrg_out, buf_sinks, M, 6552, 6528,   24);
                    } else {
                        enc_gemm_conc_stage1(enc, buf_k_norm, 0, L.w_qkvrg_all, 6552 * kHidden * 2, buf_k_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_v_norm, 0, L.w_qkvrg_all, 7576 * kHidden * 2, buf_v_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 0    * kHidden * 2, buf_q_raw, 0, nil, 0, M, 3072, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 3072 * kHidden * 2, buf_r_raw, 0, nil, 0, M,  384, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 3456 * kHidden * 2, buf_gate,  0, nil, 0, M, 3072, kHidden, false, sk_cursor, pending_sk);
                        enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 6528 * kHidden * 2, buf_sinks, 0, nil, 0, M,   24, kHidden, false, sk_cursor, pending_sk);
                    }
                    k_raw_buf = buf_k_raw; v_raw_buf = buf_v_raw;
                    q_raw_buf = buf_q_raw; r_raw_buf = buf_r_raw; gate_buf = buf_gate; sink_buf = buf_sinks;
                }
            } else {
                if (M <= 8) {
                    enc_gemm(enc, buf_q_norm, 0, L.w_qkvrg_all, 0, buf_qkvrg_out, 0, nil, 0, M, 6552, kHidden, false);
                    enc_gemm(enc, buf_k_norm, 0, L.w_k_all,     0, buf_k_all_out, 0, nil, 0, M, 1056, kHidden, false);
                    enc_gemm(enc, buf_v_norm, 0, L.w_v_all,     0, buf_v_all_out, 0, nil, 0, M, 1056, kHidden, false);
                    enc_extract(enc, buf_qkvrg_out, buf_q_raw, M, 6552, 0,    3072);
                    enc_extract(enc, buf_qkvrg_out, buf_r_raw, M, 6552, 3072,  384);
                    enc_extract(enc, buf_qkvrg_out, buf_gate,  M, 6552, 3456, 3072);
                    enc_extract(enc, buf_qkvrg_out, buf_sinks, M, 6552, 6528,   24);
                    enc_extract(enc, buf_k_all_out, buf_k_raw, M, 1056, 0,    1024);
                    enc_extract(enc, buf_k_all_out, buf_k_dyn, M, 1056, 1024,   32);
                    enc_extract(enc, buf_v_all_out, buf_v_raw, M, 1056, 0,    1024);
                    enc_extract(enc, buf_v_all_out, buf_v_dyn, M, 1056, 1024,   32);
                } else {
                    enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 0    * kHidden * 2, buf_q_raw, 0, nil, 0, M, 3072, kHidden, false, sk_cursor, pending_sk);
                    enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 3072 * kHidden * 2, buf_r_raw, 0, nil, 0, M,  384, kHidden, false, sk_cursor, pending_sk);
                    enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 3456 * kHidden * 2, buf_gate,  0, nil, 0, M, 3072, kHidden, false, sk_cursor, pending_sk);
                    enc_gemm_conc_stage1(enc, buf_q_norm, 0, L.w_qkvrg_all, 6528 * kHidden * 2, buf_sinks, 0, nil, 0, M,   24, kHidden, false, sk_cursor, pending_sk);
                    enc_gemm_conc_stage1(enc, buf_k_norm, 0, L.w_k_all,     0    * kHidden * 2, buf_k_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, pending_sk);
                    enc_gemm_conc_stage1(enc, buf_k_norm, 0, L.w_k_all,     1024 * kHidden * 2, buf_k_dyn, 0, nil, 0, M,   32, kHidden, false, sk_cursor, pending_sk);
                    enc_gemm_conc_stage1(enc, buf_v_norm, 0, L.w_v_all,     0    * kHidden * 2, buf_v_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, pending_sk);
                    enc_gemm_conc_stage1(enc, buf_v_norm, 0, L.w_v_all,     1024 * kHidden * 2, buf_v_dyn, 0, nil, 0, M,   32, kHidden, false, sk_cursor, pending_sk);
                }
                q_raw_buf = buf_q_raw; r_raw_buf = buf_r_raw; gate_buf = buf_gate; sink_buf = buf_sinks;
                k_raw_buf = buf_k_raw; k_dyn_buf = buf_k_dyn; v_raw_buf = buf_v_raw; v_dyn_buf = buf_v_dyn;
            }
            if (conc_pf) {
                if (!pending_sk.empty()) enc_gemm_flush_sk(enc, pending_sk, sk_cursor);
                else                     [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 4. Fused KV SConv + Clip/V-Norm + Direct KV Cache Write
            KvSconvParams kp{M, pos_start, vc.kv_cap, L.full ? 0u : 1u, 1u, kQkClip, kRmsEps};
            KvSconvParams vp{M, pos_start, vc.kv_cap, L.full ? 0u : 1u, 0u, kQkClip, kRmsEps};
            if (M > 8) {
                if (!L.full) {
                    [enc setComputePipelineState:pso_kv_sconv_static_par];
                    [enc setBuffer:k_raw_buf offset:k_raw_off atIndex:0];
                    [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.conv_k offset:0 atIndex:2];
                    [enc setBuffer:vc.k_cache offset:0 atIndex:3];
                    [enc setBytes:&kp length:sizeof(kp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setBuffer:v_raw_buf offset:v_raw_off atIndex:0];
                    [enc setBuffer:L.v_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.conv_v offset:0 atIndex:2];
                    [enc setBuffer:vc.v_cache offset:0 atIndex:3];
                    [enc setBytes:&vp length:sizeof(vp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_kv_sconv_dynamic_par];
                    [enc setBuffer:k_raw_buf offset:k_raw_off atIndex:0];
                    [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:k_dyn_buf offset:k_dyn_off atIndex:2];
                    [enc setBuffer:vc.conv_k offset:0 atIndex:3];
                    [enc setBuffer:vc.k_cache offset:0 atIndex:4];
                    [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setBuffer:v_raw_buf offset:v_raw_off atIndex:0];
                    [enc setBuffer:L.v_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:v_dyn_buf offset:v_dyn_off atIndex:2];
                    [enc setBuffer:vc.conv_v offset:0 atIndex:3];
                    [enc setBuffer:vc.v_cache offset:0 atIndex:4];
                    [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else if (!L.full) {
                [enc setComputePipelineState:pso_kv_sconv_static];
                [enc setBuffer:k_raw_buf offset:k_raw_off atIndex:0];
                [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.conv_k offset:0 atIndex:2];
                [enc setBuffer:vc.k_cache offset:0 atIndex:3];
                [enc setBytes:&kp length:sizeof(kp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setBuffer:v_raw_buf offset:v_raw_off atIndex:0];
                [enc setBuffer:L.v_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.conv_v offset:0 atIndex:2];
                [enc setBuffer:vc.v_cache offset:0 atIndex:3];
                [enc setBytes:&vp length:sizeof(vp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_kv_sconv_dynamic];
                [enc setBuffer:k_raw_buf offset:k_raw_off atIndex:0];
                [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
                [enc setBuffer:k_dyn_buf offset:k_dyn_off atIndex:2];
                [enc setBuffer:vc.conv_k offset:0 atIndex:3];
                [enc setBuffer:vc.k_cache offset:0 atIndex:4];
                [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setBuffer:v_raw_buf offset:v_raw_off atIndex:0];
                [enc setBuffer:L.v_sconv_w offset:0 atIndex:1];
                [enc setBuffer:v_dyn_buf offset:v_dyn_off atIndex:2];
                [enc setBuffer:vc.conv_v offset:0 atIndex:3];
                [enc setBuffer:vc.v_cache offset:0 atIndex:4];
                [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // 5. Fused Q clip + Rel clip + tau + Hardware MMA Rel logits proj (concurrent with KV SConv when M > 8!)
            {
                QRelParams qrp{M, pos_start, L.full ? 1u : 0u, kQkClip, kRelClip, kLogFloor, kLogAlpha};
                if (conc_pf) {
                    [enc setComputePipelineState:pso_q_rel_clip_pf];
                    [enc setBuffer:q_raw_buf offset:q_raw_off atIndex:0];
                    [enc setBuffer:r_raw_buf offset:r_raw_off atIndex:1];
                    [enc setBuffer:L.q_l2_scale offset:0 atIndex:2];
                    [enc setBuffer:L.rel_l2_scale offset:0 atIndex:3];
                    [enc setBuffer:buf_q_ready offset:0 atIndex:4];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:5];
                    [enc setBytes:&qrp length:sizeof(qrp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_q_rel_prep];
                    [enc setBuffer:q_raw_buf offset:q_raw_off atIndex:0];
                    [enc setBuffer:r_raw_buf offset:r_raw_off atIndex:1];
                    [enc setBuffer:L.q_l2_scale offset:0 atIndex:2];
                    [enc setBuffer:L.rel_l2_scale offset:0 atIndex:3];
                    [enc setBuffer:L.rel_proj offset:0 atIndex:4];
                    [enc setBuffer:buf_q_ready offset:0 atIndex:5];
                    [enc setBuffer:buf_rel_bias offset:0 atIndex:6];
                    [enc setBytes:&qrp length:sizeof(qrp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            if (conc_pf) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                // Burst 1c: hardware MMA rel_proj [M*24, 16] @ [16, 1024] + KV conv_k/conv_v tail3 in parallel!
                uint32_t R_rel = M * kNumHeads;
                [enc setComputePipelineState:pso_rel_proj_mma_pf];
                [enc setBuffer:buf_moe_partial offset:0 atIndex:0];
                [enc setBuffer:L.rel_proj offset:0 atIndex:1];
                [enc setBuffer:buf_rel_bias offset:0 atIndex:2];
                [enc setBytes:&R_rel length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16u, (R_rel + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                uint32_t D_kv = kKvDim;
                [enc setComputePipelineState:pso_sconv_tail3];
                [enc setBuffer:k_raw_buf offset:k_raw_off atIndex:0]; [enc setBuffer:vc.conv_k offset:0 atIndex:1];
                [enc setBytes:&M length:4 atIndex:2]; [enc setBytes:&D_kv length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setBuffer:v_raw_buf offset:v_raw_off atIndex:0]; [enc setBuffer:vc.conv_v offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(D_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        // 6. Attention Core (Split-KV Decode/Verify OR Banded FlashAttention Prefill) + Fused Sigmoid Gate!
        {
            uint32_t eff_k = L.full ? (pos_start + M) : std::min<uint32_t>(pos_start + M, kSwaWindow);
            if (M <= 8) {
                uint32_t nsplits = 4;
                if (eff_k > 16384) nsplits = 32;
                else if (eff_k > 4096) nsplits = 16;
                else if (eff_k > 1024) nsplits = 8;
                AttnParams ap{M, pos_start, vc.kv_cap, L.full ? 0u : 1u, L.full ? 0u : kSwaWindow, nsplits, kAttnScale};
                [enc setComputePipelineState:pso_attn_decode_fast];
                [enc setBuffer:buf_q_ready offset:0 atIndex:0];
                [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                [enc setBuffer:vc.v_cache offset:0 atIndex:2];
                [enc setBuffer:buf_rel_bias offset:0 atIndex:3];
                [enc setBuffer:sink_buf offset:sink_off atIndex:4];
                [enc setBuffer:gate_buf offset:gate_off atIndex:5];
                [enc setBuffer:buf_attn_out offset:0 atIndex:6];
                [enc setBuffer:buf_split_out offset:0 atIndex:7];
                [enc setBuffer:buf_split_ml offset:0 atIndex:8];
                [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(nsplits, kNumHeads, M) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (nsplits > 1) {
                    [enc setComputePipelineState:pso_attn_split_reduce];
                    [enc setBuffer:buf_split_out offset:0 atIndex:0];
                    [enc setBuffer:buf_split_ml offset:0 atIndex:1];
                    [enc setBuffer:gate_buf offset:gate_off atIndex:2];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                const bool use_2pass_far = L.full && (pos_start >= 2048u);
                if (use_2pass_far) {
                    AttnParams ap{M, pos_start, vc.kv_cap, 0u, 0u, 1u, kAttnScale};
                    size_t far_ml_off = size_t(M) * kNumHeads * kHeadDim * 4u;
                    [enc setComputePipelineState:pso_attn_prefill_far_1h];
                    [enc setBuffer:buf_q_ready offset:0 atIndex:0];
                    [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                    [enc setBuffer:vc.v_cache offset:0 atIndex:2];
                    [enc setBuffer:sink_buf offset:sink_off atIndex:3];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:4];
                    [enc setBuffer:buf_moe_partial offset:far_ml_off atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, kNumHeads, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:pso_attn_prefill_near_gqa3];
                    [enc setBuffer:buf_q_ready offset:0 atIndex:0];
                    [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                    [enc setBuffer:vc.v_cache offset:0 atIndex:2];
                    [enc setBuffer:buf_rel_bias offset:0 atIndex:3];
                    [enc setBuffer:gate_buf offset:gate_off atIndex:4];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                    [enc setBuffer:buf_moe_partial offset:far_ml_off atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, kNumKvHeads, 1)
                        threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                } else {
                    AttnParams ap{M, pos_start, vc.kv_cap, L.full ? 0u : 1u, L.full ? 0u : kSwaWindow, 1u, kAttnScale};
                    [enc setComputePipelineState:pso_attn_prefill_gqa3];
                    [enc setBuffer:buf_q_ready offset:0 atIndex:0];
                    [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                    [enc setBuffer:vc.v_cache offset:0 atIndex:2];
                    [enc setBuffer:buf_rel_bias offset:0 atIndex:3];
                    [enc setBuffer:sink_buf offset:sink_off atIndex:4];
                    [enc setBuffer:gate_buf offset:gate_off atIndex:5];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, kNumKvHeads, 1)
                        threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                }
                // End Burst 1 concurrent encoder and resume serial encoder
                [enc endEncoding];
                enc = [cb computeCommandEncoder];
            }
        }

        // 7. O-Proj + Post-Attention SConv + Residual / Block-Boundary Update
        if (M == 1) {
            OProjSconvParams op{kHidden, kQDim, L.block_boundary ? 0u : 1u};
            [enc setComputePipelineState:pso_o_proj_post_sconv_wide];
            [enc setBuffer:buf_attn_out offset:0 atIndex:0];
            [enc setBuffer:L.w_o offset:0 atIndex:1];
            [enc setBuffer:L.attn_sconv_w offset:0 atIndex:2];
            [enc setBuffer:vc.conv_attn offset:0 atIndex:3];
            [enc setBuffer:buf_h offset:0 atIndex:4];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:5];
            [enc setBytes:&op length:sizeof(op) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            if (M >= 128) {
                // P7e + P9d: flash_attn_prefill_* emits FP16*128 directly into buf_attn_out; Private tiled O-proj (0-ULP exact!)
                GemmParams gp_o{M, kHidden, kQDim, 0u};
                if (M >= 256) {
                    [enc setComputePipelineState:pso_f16_gemm_o_pk_64x64];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:0];
                    [enc setBuffer:L.w_o_pf_f16 offset:0 atIndex:1];
                    [enc setBuffer:buf_o_out offset:0 atIndex:2];
                    [enc setBytes:&gp_o length:sizeof(gp_o) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64u, (M + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_f16_gemm_o_pk_32x64];
                    [enc setBuffer:buf_attn_out offset:0 atIndex:0];
                    [enc setBuffer:L.w_o_pf_f16 offset:0 atIndex:1];
                    [enc setBuffer:buf_o_out offset:0 atIndex:2];
                    [enc setBytes:&gp_o length:sizeof(gp_o) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64u, (M + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                enc_gemm(enc, buf_attn_out, 0, L.w_o, 0, buf_o_out, 0, nil, 0, M, kHidden, kQDim, false);
            }
            PostSconvParams psp{M, kHidden, L.block_boundary ? 0u : 1u, 0u, 0u};
            if (M > 8) {
                [enc setComputePipelineState:pso_post_sconv_par];
                [enc setBuffer:buf_o_out offset:0 atIndex:0]; [enc setBuffer:L.attn_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.conv_attn offset:0 atIndex:2]; [enc setBuffer:buf_h offset:0 atIndex:3];
                [enc setBuffer:buf_res_f32 offset:0 atIndex:4]; [enc setBuffer:buf_res_f32 offset:0 atIndex:5];
                [enc setBuffer:buf_h offset:0 atIndex:6]; [enc setBytes:&psp length:sizeof(psp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc setComputePipelineState:pso_sconv_tail3];
                [enc setBuffer:buf_o_out offset:0 atIndex:0]; [enc setBuffer:vc.conv_attn offset:0 atIndex:1];
                [enc setBytes:&M length:4 atIndex:2]; [enc setBytes:&D length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(kHidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_post_sconv];
                [enc setBuffer:buf_o_out offset:0 atIndex:0];
                [enc setBuffer:L.attn_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.conv_attn offset:0 atIndex:2];
                [enc setBuffer:buf_h offset:0 atIndex:3];
                [enc setBuffer:buf_res_f32 offset:0 atIndex:4];
                [enc setBuffer:buf_res_f32 offset:0 atIndex:5];
                [enc setBuffer:buf_h offset:0 atIndex:6];
                [enc setBytes:&psp length:sizeof(psp) atIndex:7];
                [enc dispatchThreads:MTLSizeMake(kHidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        if (L.block_boundary) {
            num_blocks += 1;
        }

        // 8. MLP DepthAttention (+ MessageGate) + Post-Attention RMSNorm
        if (M == 1 && !has_messages) {
            SuperEntryParams sep{num_blocks, 1u, kHidden, max_chunk, 0u, kDepthScale, kRmsEps};
            [enc setComputePipelineState:pso_super_mlp_entry_288];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
            [enc setBuffer:buf_h offset:0 atIndex:1];
            [enc setBuffer:buf_block_states offset:0 atIndex:2];
            [enc setBuffer:L.mlp_res_q offset:0 atIndex:3];
            [enc setBuffer:L.mlp_norm offset:0 atIndex:4];
            [enc setBuffer:buf_mlp_norm offset:0 atIndex:5];
            [enc setBytes:&sep length:sizeof(sep) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
        } else if (M == 1 && has_messages) {
            // Sprint 2 E2b: 6 serial dispatches -> 3 dispatches (+ MLP RMSNorm fused into Router!)
            SuperEntryParams sep{num_blocks, 1u, kHidden, max_chunk, 0u, kDepthScale, kRmsEps};
            [enc setComputePipelineState:pso_super_mlp_entry_msg_288];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
            [enc setBuffer:buf_block_states offset:0 atIndex:1];
            [enc setBuffer:L.mlp_res_q offset:0 atIndex:2];
            [enc setBuffer:buf_messages offset:0 atIndex:3];
            [enc setBuffer:buf_mlp_in offset:0 atIndex:4];
            [enc setBuffer:buf_msg_cat offset:0 atIndex:5];
            [enc setBytes:&sep length:sizeof(sep) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

            [enc setComputePipelineState:pso_msg_down_1x];
            [enc setBuffer:buf_msg_cat offset:0 atIndex:0];
            [enc setBuffer:L.ctrl[3].down_w offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_msg_apply_1x];
            [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
            [enc setBuffer:buf_messages offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z offset:0 atIndex:2];
            [enc setBuffer:L.ctrl_mlp_fg_w offset:0 atIndex:3];
            [enc setBuffer:buf_msg_y offset:0 atIndex:4];
            [enc setBuffer:buf_msg_part_ss offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(36, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M > 8) {
            [enc setComputePipelineState:pso_unweighted_f32_f32_reg576];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
            [enc setBuffer:buf_normed_res offset:0 atIndex:1];
            [enc setBytes:&eps length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

            DepthAttnParams dp{num_blocks, 1u, kHidden, max_chunk, 0, kDepthScale};
            [enc setComputePipelineState:pso_depth_attn_pf_q1[num_blocks]];
            [enc setBuffer:buf_block_states offset:0 atIndex:0];
            [enc setBuffer:buf_normed_res offset:0 atIndex:1];
            [enc setBuffer:L.mlp_res_q offset:0 atIndex:2];
            [enc setBuffer:buf_mlp_in offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

            if (!has_messages) {
                [enc setComputePipelineState:pso_rmsnorm_f32_bf16_reg576];
                [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
                [enc setBuffer:L.mlp_norm offset:0 atIndex:1];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:2];
                [enc setBytes:&eps length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_msg_prep_1x_pf_576];
                [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
                [enc setBuffer:buf_messages offset:0 atIndex:1];
                [enc setBuffer:buf_msg_cat offset:0 atIndex:2];
                [enc setBytes:&eps length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                enc_gemm(enc, buf_msg_cat, 0, L.ctrl[3].down_w, 0, buf_msg_z, 0, nil, 0, M, kGateRank, 2u * kHidden, false);

                MsgApplyPfParams mp{M, D, 1u, 0u, 3u};
                [enc setComputePipelineState:pso_msg_apply_pf_h16];
                [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
                [enc setBuffer:buf_messages offset:0 atIndex:1];
                [enc setBuffer:buf_msg_z offset:0 atIndex:2];
                [enc setBuffer:L.ctrl[3].forget_w offset:0 atIndex:3];
                [enc setBuffer:L.ctrl[3].gain_w offset:0 atIndex:4];
                [enc setBuffer:buf_msg_y offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_rmsnorm_f32_bf16_reg576];
                [enc setBuffer:buf_msg_y offset:0 atIndex:0];
                [enc setBuffer:L.mlp_norm offset:0 atIndex:1];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:2];
                [enc setBytes:&eps length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:pso_unweighted_f32_f32];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
            [enc setBuffer:buf_normed_res offset:0 atIndex:1];
            [enc setBytes:&D length:4 atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

            DepthAttnParams dp{num_blocks, 1u, kHidden, max_chunk, 0, kDepthScale};
            [enc setComputePipelineState:pso_depth_attn];
            [enc setBuffer:buf_block_states offset:0 atIndex:0];
            [enc setBuffer:buf_normed_res offset:0 atIndex:1];
            [enc setBuffer:L.mlp_res_q offset:0 atIndex:2];
            [enc setBuffer:buf_mlp_in offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

            if (!has_messages) {
                [enc setComputePipelineState:pso_rmsnorm_f32_bf16];
                [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
                [enc setBuffer:L.mlp_norm offset:0 atIndex:1];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
            } else {
                enc_msg_gate_and_norm(enc, buf_mlp_in, 1, 0, 3, L.ctrl[3], L.mlp_norm, buf_mlp_norm, M);
            }
        }

        // 9 & 10. MoE Router + Experts + Post-MLP SConv + Residual -> buf_h (BF16)
        if (M == 1) {
            float rscale = kRouteScale;
            if (has_messages) {
                [enc setComputePipelineState:pso_moe_router_from_y];
                [enc setBuffer:buf_msg_y offset:0 atIndex:0];
                [enc setBuffer:buf_msg_part_ss offset:0 atIndex:1];
                [enc setBuffer:L.mlp_norm offset:0 atIndex:2];
                [enc setBuffer:L.router_w offset:0 atIndex:3];
                [enc setBuffer:L.router_bias offset:0 atIndex:4];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:5];
                [enc setBuffer:buf_router_logits offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_moe_router_wide];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                [enc setBuffer:L.router_w offset:0 atIndex:1];
                [enc setBuffer:L.router_bias offset:0 atIndex:2];
                [enc setBuffer:buf_router_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Ultra-fast 512B-burst uint4 q1 MoE for M==1 (0.000 ULP bit-exact parity with B=2..8 q1/q4!)
            uint32_t M1 = 1u;
            [enc setComputePipelineState:pso_moe_select_dedup_b];
            [enc setBuffer:buf_router_logits offset:0 atIndex:0];
            [enc setBuffer:buf_top_idx offset:0 atIndex:1];
            [enc setBuffer:buf_top_w offset:0 atIndex:2];
            [enc setBuffer:buf_u1_e offset:0 atIndex:3];
            [enc setBuffer:buf_u1_slot offset:0 atIndex:4];
            [enc setBuffer:buf_unique_e offset:0 atIndex:5];
            [enc setBuffer:buf_exp_count offset:0 atIndex:6];
            [enc setBuffer:buf_exp_slots offset:0 atIndex:7];
            [enc setBuffer:buf_num_unique offset:0 atIndex:8];
            [enc setBytes:&M1 length:4 atIndex:9];
            [enc setBytes:&rscale length:4 atIndex:10];
            [enc setBuffer:buf_mlp_norm offset:0 atIndex:11];
            [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (!L.mxfp8) {
                [enc setComputePipelineState:pso_moe_w13_nvfp4_q1];
                [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                [enc setBuffer:buf_u1_e offset:0 atIndex:1];
                [enc setBuffer:buf_u1_slot offset:0 atIndex:2];
                [enc setBuffer:L.w13_q offset:0 atIndex:3];
                [enc setBuffer:L.w13_s offset:0 atIndex:4];
                [enc setBuffer:L.w13_gs offset:0 atIndex:5];
                [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:pso_moe_w2_nvfp4_q1];
                [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                [enc setBuffer:buf_top_w offset:0 atIndex:1];
                [enc setBuffer:buf_u1_e offset:0 atIndex:2];
                [enc setBuffer:buf_u1_slot offset:0 atIndex:3];
                [enc setBuffer:L.w2_q offset:0 atIndex:4];
                [enc setBuffer:L.w2_s offset:0 atIndex:5];
                [enc setBuffer:L.w2_gs offset:0 atIndex:6];
                [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_moe_w13_mxfp8_q1];
                [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                [enc setBuffer:buf_u1_e offset:0 atIndex:1];
                [enc setBuffer:buf_u1_slot offset:0 atIndex:2];
                [enc setBuffer:L.w13_q offset:0 atIndex:3];
                [enc setBuffer:L.w13_s offset:0 atIndex:4];
                [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:pso_moe_w2_mxfp8_q1];
                [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                [enc setBuffer:buf_top_w offset:0 atIndex:1];
                [enc setBuffer:buf_u1_e offset:0 atIndex:2];
                [enc setBuffer:buf_u1_slot offset:0 atIndex:3];
                [enc setBuffer:L.w2_q offset:0 atIndex:4];
                [enc setBuffer:L.w2_s offset:0 atIndex:5];
                [enc setBuffer:buf_moe_partial offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            [enc setComputePipelineState:pso_post_mlp_sconv_reduce_b];
            [enc setBuffer:buf_moe_partial offset:0 atIndex:0];
            [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:1];
            [enc setBuffer:vc.conv_mlp offset:0 atIndex:2];
            [enc setBuffer:vc.conv_mlp_hist offset:0 atIndex:3];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:4];
            [enc setBuffer:buf_h offset:0 atIndex:5];
            [enc setBytes:&M1 length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(kHidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            float rscale = kRouteScale;
            if (M <= 8) {
                [enc setComputePipelineState:pso_moe_router_logits];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                [enc setBuffer:L.router_w offset:0 atIndex:1];
                [enc setBuffer:buf_router_logits offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_gemm(enc, buf_mlp_norm, 0, L.router_w, 0, nil, 0, buf_router_logits, 0, M, kNumExperts, kHidden, true);
            }
            [enc setComputePipelineState:pso_moe_router_select];
            [enc setBuffer:buf_router_logits offset:0 atIndex:0];
            [enc setBuffer:L.router_bias offset:0 atIndex:1];
            [enc setBuffer:buf_top_idx offset:0 atIndex:2];
            [enc setBuffer:buf_top_w offset:0 atIndex:3];
            [enc setBytes:&rscale length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (M >= 64) {
                // P6a: Sort + BF16->FP16 X cast, then end encoder so indirect dispatch args are visible!
                [enc setComputePipelineState:pso_moe_pf_sort_tiles];
                [enc setBuffer:buf_top_idx offset:0 atIndex:0];
                [enc setBuffer:buf_pf_sorted_slots offset:0 atIndex:1];
                [enc setBuffer:buf_pf_tile_desc offset:0 atIndex:2];
                [enc setBuffer:buf_pf_ind_args offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t nu8 = M * (kHidden / 8u);
                [enc setComputePipelineState:pso_bf16_to_f16_vec8];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                [enc setBuffer:buf_mlp_norm_f16 offset:0 atIndex:1];
                [enc setBytes:&nu8 length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nu8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc endEncoding];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

                if (!L.mxfp8) {
                    // P9 Zero-VRAM trim3 NVFP4 4-Queue (BM64/32/16/8, all TG=128 maxTG=832, 16.18/16.50 TFLOP/s!)
                    [enc setComputePipelineState:pso_moe_pf_w13_nvfp4_bm64];
                    [enc setBuffer:buf_mlp_norm_f16 offset:0 atIndex:0];
                    [enc setBuffer:buf_pf_sorted_slots offset:0 atIndex:1];
                    [enc setBuffer:buf_pf_tile_desc offset:0 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_act offset:0 atIndex:6];
                    [enc setBuffer:buf_lut_nvfp4_c13 offset:0 atIndex:7];
                    [enc setBuffer:buf_lut_e4m3_f32 offset:0 atIndex:8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w13_nvfp4];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w13_nvfp4_bm16];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w13_nvfp4_bm8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:pso_moe_pf_w2_nvfp4_bm64];
                    [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                    [enc setBuffer:buf_pf_sorted_slots offset:0 atIndex:1];
                    [enc setBuffer:buf_top_w offset:0 atIndex:2];
                    [enc setBuffer:buf_pf_tile_desc offset:0 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:6];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                    [enc setBuffer:buf_lut_nvfp4_c13 offset:0 atIndex:8];
                    [enc setBuffer:buf_lut_e4m3_f32 offset:0 atIndex:9];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w2_nvfp4];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w2_nvfp4_bm16];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w2_nvfp4_bm8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_moe_pf_w13_mxfp8_bm64];
                    [enc setBuffer:buf_mlp_norm_f16 offset:0 atIndex:0];
                    [enc setBuffer:buf_pf_sorted_slots offset:0 atIndex:1];
                    [enc setBuffer:buf_pf_tile_desc offset:0 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:buf_moe_act offset:0 atIndex:5];
                    [enc setBuffer:buf_lut_ue8m0_p8_h offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w13_mxfp8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w13_mxfp8_bm16];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w13_mxfp8_bm8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:pso_moe_pf_w2_mxfp8_bm64];
                    [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                    [enc setBuffer:buf_pf_sorted_slots offset:0 atIndex:1];
                    [enc setBuffer:buf_top_w offset:0 atIndex:2];
                    [enc setBuffer:buf_pf_tile_desc offset:0 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:6];
                    [enc setBuffer:buf_lut_ue8m0_p8_h offset:0 atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w2_mxfp8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w2_mxfp8_bm16];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_moe_pf_w2_mxfp8_bm8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                enc = [cb computeCommandEncoder];

                // P6c: 0-ULP Fused Top-8 MoE Reduce + Post-MLP Short Conv + Residual (zero buf_moe_out!)
                [enc setComputePipelineState:pso_post_sconv_moe_reduce_par];
                [enc setBuffer:buf_moe_partial offset:0 atIndex:0];
                [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.conv_mlp offset:0 atIndex:2];
                [enc setBuffer:buf_res_f32 offset:0 atIndex:3];
                [enc setBuffer:buf_h offset:0 atIndex:4];
                [enc setBuffer:buf_moe_out offset:0 atIndex:5];
                [enc setBytes:&M length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                uint32_t m_tail3 = 3u;
                [enc setComputePipelineState:pso_sconv_tail3];
                [enc setBuffer:buf_moe_out offset:0 atIndex:0];
                [enc setBuffer:vc.conv_mlp offset:0 atIndex:1];
                [enc setBytes:&m_tail3 length:4 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(kHidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (!L.mxfp8) {
                [enc setComputePipelineState:pso_moe_w13_nvfp4];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx offset:0 atIndex:1];
                [enc setBuffer:L.w13_q offset:0 atIndex:2];
                [enc setBuffer:L.w13_s offset:0 atIndex:3];
                [enc setBuffer:L.w13_gs offset:0 atIndex:4];
                [enc setBuffer:buf_moe_act offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 4, kTopK, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_w2_nvfp4];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc setBuffer:L.w2_q offset:0 atIndex:3];
                [enc setBuffer:L.w2_s offset:0 atIndex:4];
                [enc setBuffer:L.w2_gs offset:0 atIndex:5];
                [enc setBuffer:buf_moe_out offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_moe_w13_mxfp8];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx offset:0 atIndex:1];
                [enc setBuffer:L.w13_q offset:0 atIndex:2];
                [enc setBuffer:L.w13_s offset:0 atIndex:3];
                [enc setBuffer:buf_moe_act offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 4, kTopK, M) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_moe_w2_mxfp8];
                [enc setBuffer:buf_moe_act offset:0 atIndex:0];
                [enc setBuffer:buf_top_idx offset:0 atIndex:1];
                [enc setBuffer:buf_top_w offset:0 atIndex:2];
                [enc setBuffer:L.w2_q offset:0 atIndex:3];
                [enc setBuffer:L.w2_s offset:0 atIndex:4];
                [enc setBuffer:buf_moe_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (M < 64) {
                PostSconvParams psp{M, kHidden, 0u, 1u, 1u};
                if (M > 8) {
                    [enc setComputePipelineState:pso_post_sconv_par];
                    [enc setBuffer:buf_moe_out offset:0 atIndex:0]; [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.conv_mlp offset:0 atIndex:2]; [enc setBuffer:buf_h offset:0 atIndex:3];
                    [enc setBuffer:buf_res_f32 offset:0 atIndex:4]; [enc setBuffer:buf_res_f32 offset:0 atIndex:5];
                    [enc setBuffer:buf_h offset:0 atIndex:6]; [enc setBytes:&psp length:sizeof(psp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:pso_sconv_tail3];
                    [enc setBuffer:buf_moe_out offset:0 atIndex:0]; [enc setBuffer:vc.conv_mlp offset:0 atIndex:1];
                    [enc setBytes:&M length:4 atIndex:2]; [enc setBytes:&D length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(kHidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_post_sconv];
                    [enc setBuffer:buf_moe_out offset:0 atIndex:0];
                    [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.conv_mlp offset:0 atIndex:2];
                    [enc setBuffer:buf_h offset:0 atIndex:3];
                    [enc setBuffer:buf_res_f32 offset:0 atIndex:4];
                    [enc setBuffer:buf_res_f32 offset:0 atIndex:5];
                    [enc setBuffer:buf_h offset:0 atIndex:6];
                    [enc setBytes:&psp length:sizeof(psp) atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(kHidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }
    }

    void ensure_sample_buffers() {
        if (buf_sample_logits) return;
        buf_sample_logits    = make_buf(8 * size_t(kVocabUnpad) * 4);
        buf_sample_part_ml   = make_buf(8 * 1001 * 8);
        buf_sample_row_stats = make_buf(8 * 8);
        buf_sample_cand_cnt  = make_buf(8 * 4);
        buf_sample_cand_tok  = make_buf(8 * 2048 * 4);
        buf_sample_cand_prob = make_buf(8 * 2048 * 4);
        buf_df2_q_ids        = make_buf(7 * 16 * 4);
        buf_df2_q_probs      = make_buf(7 * 16 * 4);
    }

    void enc_sample_lm_head(id<MTLComputeCommandEncoder> enc, uint32_t M_rows, float inv_temp, bool is_conc) {
        auto bar = [&]() {
            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        [enc setComputePipelineState:pso_target_prep_f16];
        [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
        [enc setBuffer:buf_lm_x_f16 offset:0 atIndex:1];
        [enc setBytes:&M_rows length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(kHidden / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();

        SampleLmParams slp{kVocabUnpad, M_rows, kFinalCap, inv_temp, 5e-4f, 0u};
        [enc setComputePipelineState:pso_target_lm_logits_b];
        [enc setBuffer:buf_lm_x_f16 offset:0 atIndex:0];
        [enc setBuffer:w_unembed offset:0 atIndex:1];
        [enc setBuffer:buf_sample_logits offset:0 atIndex:2];
        [enc setBuffer:buf_sample_part_ml offset:0 atIndex:3];
        [enc setBytes:&slp length:sizeof(slp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1001u, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
        bar();

        [enc setComputePipelineState:pso_target_logits_row_stats];
        [enc setBuffer:buf_sample_part_ml offset:0 atIndex:0];
        [enc setBuffer:buf_sample_row_stats offset:0 atIndex:1];
        [enc setBuffer:buf_sample_cand_cnt offset:0 atIndex:2];
        [enc setBytes:&slp length:sizeof(slp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();

        [enc setComputePipelineState:pso_target_logits_collect];
        [enc setBuffer:buf_sample_logits offset:0 atIndex:0];
        [enc setBuffer:buf_sample_row_stats offset:0 atIndex:1];
        [enc setBuffer:buf_sample_cand_cnt offset:0 atIndex:2];
        [enc setBuffer:buf_sample_cand_tok offset:0 atIndex:3];
        [enc setBuffer:buf_sample_cand_prob offset:0 atIndex:4];
        [enc setBytes:&slp length:sizeof(slp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(128u, M_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Build 100% mathematically exact top_p nucleus distribution for row_m from GPU outputs!
    void build_exact_target_nucleus(uint32_t row_m, float top_p, std::vector<std::pair<int32_t, float>>& out) {
        out.clear();
        const uint32_t cnt = static_cast<const uint32_t*>(buf_sample_cand_cnt.contents)[row_m];
        const int32_t* ctok = static_cast<const int32_t*>(buf_sample_cand_tok.contents) + size_t(row_m) * 2048u;
        const float*   cprb = static_cast<const float*>(buf_sample_cand_prob.contents) + size_t(row_m) * 2048u;

        double col_sum = 0.0;
        if (cnt > 0u && cnt <= 2048u) {
            out.reserve(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                float p = cprb[i];
                col_sum += double(p);
                out.emplace_back(ctok[i], p);
            }
        }

        if (out.empty() || cnt > 2048u || col_sum < double(top_p) - 1e-6) {
            // Exact full-vocab fallback (only triggers on <0.1% ultra-flat steps!)
            out.clear();
            const float* rs = static_cast<const float*>(buf_sample_row_stats.contents) + size_t(row_m) * 2u;
            const float gm = rs[0], inv_z = rs[1];
            const float* lg = static_cast<const float*>(buf_sample_logits.contents) + size_t(row_m) * kVocabUnpad;
            out.reserve(kVocabUnpad);
            for (uint32_t v = 0; v < kVocabUnpad; ++v) {
                float p = std::exp(lg[v] - gm) * inv_z;
                out.emplace_back(int32_t(v), p);
            }
        }

        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });

        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            cum += double(out[i].second);
            keep = i + 1;
            if (cum >= double(top_p)) break;
        }
        out.resize(keep);
        if (cum > 0.0) {
            float inv_c = float(1.0 / cum);
            for (auto& kv : out) kv.second *= inv_c;
        }
    }

    // Run a chunk of M tokens [1..max_chunk].
    // If compute_head is true, computes LM head on last token M-1 and sets *out_next_tok (and optional out_logits).
    void forward_chunk(
        const int32_t* tokens, uint32_t M,
        bool compute_head, bool write_logits,
        int32_t* out_next_tok,
        float* out_logits = nullptr,
        float* out_ckpts = nullptr,
        bool capture_mtp = false,
        bool skip_local_draft_kv = false,
        float sample_inv_temp = 0.0f
    ) {
        @autoreleasepool {
            std::memcpy(buf_tokens.contents, tokens, M * sizeof(int32_t));
            uint32_t pos_start = seq_pos;
            uint32_t D = kHidden;
            float eps = kRmsEps;

            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            auto capture_ckpt = [&](int ck_idx, id<MTLBuffer> src_bf16) {
                if (!out_ckpts) return;
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const uint16_t* p = static_cast<const uint16_t*>(src_bf16.contents) + size_t(M - 1) * kHidden;
                float* dst = out_ckpts + size_t(ck_idx) * kHidden;
                for (uint32_t d = 0; d < kHidden; ++d) dst[d] = bf16_to_f32_cpu(p[d]);
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
            };

            auto gpu_copy = [&](id<MTLBuffer> src, size_t src_off, id<MTLBuffer> dst, size_t dst_off, size_t nbytes) {
                uint32_t nu32 = uint32_t(nbytes / 4);
                [enc setComputePipelineState:pso_copy_u32];
                [enc setBuffer:src offset:src_off atIndex:0];
                [enc setBuffer:dst offset:dst_off atIndex:1];
                [enc setBytes:&nu32 length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nu32, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(nu32, 256), 1, 1)];
            };

            auto maybe_split_cb = [&]() {
                // Prevent macOS WindowServer GPU watchdog (Impacting Interactivity) on long prefill chunks
                if (M >= 128) {
                    [enc endEncoding];
                    [cb commit];
                    cb = [queue commandBufferWithUnretainedReferences];
                    enc = [cb computeCommandEncoder];
                }
            };

            // 0. Embed + embed_norm
            [enc setComputePipelineState:pso_embed_rmsnorm];
            [enc setBuffer:buf_tokens offset:0 atIndex:0];
            [enc setBuffer:w_embed offset:0 atIndex:1];
            [enc setBuffer:w_embed_norm offset:0 atIndex:2];
            [enc setBuffer:buf_h offset:0 atIndex:3];
            [enc setBytes:&D length:4 atIndex:4];
            [enc setBytes:&eps length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

            uint32_t num_blocks = 0;
            int visit_idx = 0;

            // Prelude: layers 0..5
            for (int lid = 0; lid < 6; ++lid) {
                if (visit_idx == 5) {
                    capture_ckpt(0, buf_h);
                    if (capture_mtp) enc_capture_mtp(enc, buf_h, M, 0);
                }
                if (M == 1) enc_layer_verify_b(enc, lid, visit_idx++, 1, pos_start, num_blocks, false);
                else        enc_layer(cb, enc, lid, visit_idx++, M, pos_start, num_blocks, false);
                if (M >= 256 && layers[lid].full) maybe_split_cb();
            }

            // Save prelude_h (num_blocks == 1, buf_block_states[0] stays untouched)
            gpu_copy(buf_h, 0, buf_prelude_h, 0, size_t(M) * kHidden * 2);
            // Early-commit prelude CB for M==1 so GPU starts immediately while CPU encodes the remaining 42 visits!
            if (M == 1 && !out_ckpts) {
                [enc endEncoding];
                [cb commit];
                cb = [queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoder];
            }

            // 3 Loop passes over layers 6..17
            for (int pass = 0; pass < 3; ++pass) {
                if (pass > 0) {
                    if (M == 1 || M > 8) {
                        [enc setComputePipelineState:(M > 8 ? pso_loop_pass_reset_pf_576 : pso_loop_pass_reset_288_b)];
                        [enc setBuffer:buf_block_states offset:size_t(2) * max_chunk * kHidden * 4 atIndex:0];
                        [enc setBuffer:buf_prelude_h offset:0 atIndex:1];
                        [enc setBuffer:buf_h offset:0 atIndex:2];
                        [enc setBuffer:buf_msg_bank_block offset:0 atIndex:3];
                        [enc setBuffer:buf_msg_bank_part offset:0 atIndex:4];
                        [enc setBytes:&eps length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(M > 8 ? 576 : 288, 1, 1)];
                    } else {
                        // bank_block = buf_block_states[2], bank_partial = unweighted_rms_norm(buf_h)
                        gpu_copy(buf_block_states, size_t(2) * max_chunk * kHidden * 4,
                                 buf_msg_bank_block, 0, size_t(M) * kHidden * 4);
                        [enc setComputePipelineState:pso_unweighted_bf16_f32];
                        [enc setBuffer:buf_h offset:0 atIndex:0];
                        [enc setBuffer:buf_msg_bank_part offset:0 atIndex:1];
                        [enc setBytes:&D length:4 atIndex:2];
                        [enc setBytes:&eps length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                        // Restore prelude_h and num_blocks = 1
                        gpu_copy(buf_prelude_h, 0, buf_h, 0, size_t(M) * kHidden * 2);
                    }
                    num_blocks = 1;
                }

                for (int loop_i = 0; loop_i < 12; ++loop_i) {
                    int lid = 6 + loop_i;
                    if (visit_idx == 17) capture_ckpt(1, buf_h);
                    else if (visit_idx == 23) {
                        capture_ckpt(2, buf_h);
                        if (capture_mtp) enc_capture_mtp(enc, buf_h, M, 1);
                    }
                    else if (visit_idx == 29) capture_ckpt(3, buf_h);
                    else if (visit_idx == 41) {
                        capture_ckpt(4, buf_h);
                        if (capture_mtp) enc_capture_mtp(enc, buf_h, M, 2);
                    }

                    if (pass > 0 && M > 1) {
                        DepthAttnParams dp{1u, 4u, kHidden, max_chunk, 0, kDepthScale};
                        [enc setComputePipelineState:(M > 8 ? pso_depth_attn_pf_q4k1 : pso_depth_attn)];
                        [enc setBuffer:buf_msg_bank_block offset:0 atIndex:0];
                        [enc setBuffer:buf_msg_bank_part offset:0 atIndex:1];
                        [enc setBuffer:w_msg_q[loop_i] offset:0 atIndex:2];
                        [enc setBuffer:buf_messages offset:0 atIndex:3];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                    }
                    if (M == 1) enc_layer_verify_b(enc, lid, visit_idx++, 1, pos_start, num_blocks, pass > 0);
                    else        enc_layer(cb, enc, lid, visit_idx++, M, pos_start, num_blocks, pass > 0);
                    if (M >= 256 && layers[lid].full) maybe_split_cb();
                }
            }

            // Postlude: layers 18..23
            for (int lid = 18; lid < 24; ++lid) {
                if (M == 1) enc_layer_verify_b(enc, lid, visit_idx++, 1, pos_start, num_blocks, false);
                else        enc_layer(cb, enc, lid, visit_idx++, M, pos_start, num_blocks, false);
                if (M >= 256 && layers[lid].full) maybe_split_cb();
            }

            // If MTP capture is enabled, compute final-normed states for ALL M tokens -> slot 3,
            // AND update drafter's persistent context KV cache right inside this Command Buffer!
            if (capture_mtp && has_mtp) {
                if (use_dflash2 && skip_local_draft_kv) {
                    enc_dflash2_update_ctx_kv(enc, M, true);
                } else {
                    SuperEntryParams sep_all{num_blocks, 1u, kHidden, max_chunk, 2u, kDepthScale, kRmsEps};
                    [enc setComputePipelineState:pso_super_mlp_entry_288_b];
                    [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_h offset:0 atIndex:1];
                    [enc setBuffer:buf_block_states offset:0 atIndex:2];
                    [enc setBuffer:w_out_query offset:0 atIndex:3];
                    [enc setBuffer:w_final_norm offset:0 atIndex:4];
                    [enc setBuffer:buf_o_out offset:0 atIndex:5];
                    [enc setBytes:&sep_all length:sizeof(sep_all) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                    enc_capture_mtp(enc, buf_o_out, M, 3);
                    enc_draft_update_ctx_kv(enc, M, skip_local_draft_kv);
                }
            }

            if (compute_head) {
                size_t last_bf16_off = size_t(M - 1) * kHidden * 2;
                if (M == 1) {
                    // Super-Fused Final depth attention + final norm (exact Gate 4 parity with verify_batch!)
                    SuperEntryParams sep{num_blocks, 1u, kHidden, max_chunk, 2u, kDepthScale, kRmsEps};
                    [enc setComputePipelineState:pso_super_mlp_entry_288_b];
                    [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_h offset:0 atIndex:1];
                    [enc setBuffer:buf_block_states offset:0 atIndex:2];
                    [enc setBuffer:w_out_query offset:0 atIndex:3];
                    [enc setBuffer:w_final_norm offset:0 atIndex:4];
                    [enc setBuffer:buf_mlp_norm offset:0 atIndex:5];
                    [enc setBytes:&sep length:sizeof(sep) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                } else {
                    // Exact MLX TG=576 unweighted RMSNorm + TG=288 depth_attention + TG=576 final RMSNorm
                    [enc setComputePipelineState:pso_unweighted_bf16_f32];
                    [enc setBuffer:buf_h offset:last_bf16_off atIndex:0];
                    [enc setBuffer:buf_normed_res offset:0 atIndex:1];
                    [enc setBytes:&D length:4 atIndex:2];
                    [enc setBytes:&eps length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                    DepthAttnParams dp{num_blocks, 1u, kHidden, max_chunk, 0, kDepthScale};
                    [enc setComputePipelineState:pso_depth_attn];
                    [enc setBuffer:buf_block_states offset:size_t(M - 1) * kHidden * 4 atIndex:0];
                    [enc setBuffer:buf_normed_res offset:0 atIndex:1];
                    [enc setBuffer:w_out_query offset:0 atIndex:2];
                    [enc setBuffer:buf_mlp_in offset:0 atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                    [enc setComputePipelineState:pso_rmsnorm_f32_bf16];
                    [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
                    [enc setBuffer:w_final_norm offset:0 atIndex:1];
                    [enc setBuffer:buf_mlp_norm offset:0 atIndex:2];
                    [enc setBytes:&D length:4 atIndex:3];
                    [enc setBytes:&eps length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                }

                if (out_ckpts) {
                    // Capture visit_48_final_norm (from buf_mlp_norm[0])
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const uint16_t* p = static_cast<const uint16_t*>(buf_mlp_norm.contents);
                    float* dst = out_ckpts + size_t(5) * kHidden;
                    for (uint32_t d = 0; d < kHidden; ++d) dst[d] = bf16_to_f32_cpu(p[d]);
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }

                // Fused LM Head + Softcap + Partial Argmax (or Exact GPU Nucleus when sample_inv_temp > 0)!
                uint32_t ntg_lm = (kVocabUnpad + 7) / 8;
                if (sample_inv_temp > 0.0f) {
                    ensure_sample_buffers();
                    enc_sample_lm_head(enc, 1u, sample_inv_temp, false);
                } else if (M == 1 && !write_logits) {
                    LmHeadParams lmp{kVocabUnpad, kHidden, kFinalCap, 1u};
                    [enc setComputePipelineState:pso_lm_head_argmax_b[1]];
                    [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:w_unembed offset:0 atIndex:1];
                    [enc setBuffer:buf_part_val offset:0 atIndex:2];
                    [enc setBuffer:buf_part_idx offset:0 atIndex:3];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_argmax_final_b];
                    [enc setBuffer:buf_part_val offset:0 atIndex:0];
                    [enc setBuffer:buf_part_idx offset:0 atIndex:1];
                    [enc setBuffer:buf_out_tok offset:0 atIndex:2];
                    [enc setBytes:&ntg_lm length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    LmHeadParams lmp{kVocabUnpad, kHidden, kFinalCap, write_logits ? 1u : 0u};
                    [enc setComputePipelineState:pso_lm_head_m1];
                    [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:w_unembed offset:0 atIndex:1];
                    [enc setBuffer:buf_logits offset:0 atIndex:2];
                    [enc setBuffer:buf_part_val offset:0 atIndex:3];
                    [enc setBuffer:buf_part_idx offset:0 atIndex:4];
                    [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_argmax_final];
                    [enc setBuffer:buf_part_val offset:0 atIndex:0];
                    [enc setBuffer:buf_part_idx offset:0 atIndex:1];
                    [enc setBuffer:buf_out_tok offset:0 atIndex:2];
                    [enc setBytes:&ntg_lm length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal GPU error: ") +
                    (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
            }

            seq_pos += M;
            if (compute_head) {
                if (out_next_tok) *out_next_tok = static_cast<int32_t*>(buf_out_tok.contents)[0];
                if (write_logits && out_logits) {
                    std::memcpy(out_logits, buf_logits.contents, kVocabUnpad * sizeof(float));
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Sprint 4A: 0-ULP Batch Verify Path (1 <= M <= 8) + Exact Conv Rollback
    // Guarantees Gate 4 (MTP ON == MTP OFF) 100.0% bit-for-bit token identical!
    // ------------------------------------------------------------------------
    void enc_capture_mtp(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, uint32_t M, uint32_t slot) {
        [enc setComputePipelineState:pso_capture_mtp_hidden];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:buf_mtp_hidden offset:0 atIndex:1];
        [enc setBytes:&slot length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(288, M, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
    }

    void enc_layer_verify_b(
        id<MTLComputeCommandEncoder> enc,
        int lid, int visit_idx, uint32_t M, uint32_t pos_start,
        uint32_t& num_blocks, bool has_messages, bool is_concurrent = false
    ) {
        const LayerWeights& L = layers[lid];
        VisitCache& vc = caches[visit_idx];
        BatchParams bp{M, 8664u};
        auto bar = [&]() {
            if (is_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };

        // 1 & 2. Attention Entry (+ MessageGate if has_messages)
        if (!has_messages) {
            uint32_t K_in = (lid == 0) ? 0u : num_blocks;
            uint32_t Q_in = L.full ? 3u : 1u;
            SuperEntryParams sep{K_in, Q_in, kHidden, max_chunk, L.block_boundary ? 1u : 0u, kDepthScale, kRmsEps};
            id<MTLBuffer> wn0 = L.full ? L.q_in_norm : L.attn_norm;
            id<MTLBuffer> wn1 = L.full ? L.k_in_norm : L.attn_norm;
            id<MTLBuffer> wn2 = L.full ? L.v_in_norm : L.attn_norm;
            [enc setComputePipelineState:pso_super_attn_entry_288_b];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:buf_block_states offset:0 atIndex:1];
            [enc setBuffer:(L.attn_res_q ? L.attn_res_q : buf_h) offset:0 atIndex:2];
            [enc setBuffer:wn0 offset:0 atIndex:3];
            [enc setBuffer:wn1 offset:0 atIndex:4];
            [enc setBuffer:wn2 offset:0 atIndex:5];
            [enc setBuffer:buf_q_norm offset:0 atIndex:6];
            [enc setBuffer:buf_k_norm offset:0 atIndex:7];
            [enc setBuffer:buf_v_norm offset:0 atIndex:8];
            [enc setBytes:&sep length:sizeof(sep) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            bar();
        } else {
            uint32_t Q_in = L.full ? 3u : 1u;
            SuperEntryParams sep{num_blocks, Q_in, kHidden, max_chunk, L.block_boundary ? 1u : 0u, kDepthScale, kRmsEps};
            [enc setComputePipelineState:pso_super_msg_attn_entry_288_b];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:buf_block_states offset:0 atIndex:1];
            [enc setBuffer:L.attn_res_q offset:0 atIndex:2];
            [enc setBuffer:buf_msg_bank_block offset:0 atIndex:3];
            [enc setBuffer:buf_msg_bank_part offset:0 atIndex:4];
            [enc setBuffer:w_msg_q[lid - 6] offset:0 atIndex:5];
            [enc setBuffer:buf_attn_in offset:0 atIndex:6];
            [enc setBuffer:buf_messages offset:0 atIndex:7];
            [enc setBuffer:buf_msg_cat_3x offset:0 atIndex:8];
            [enc setBytes:&sep length:sizeof(sep) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            bar();

            [enc setComputePipelineState:pso_batched_msg_down_3x_b[M]];
            [enc setBuffer:buf_msg_cat_3x offset:0 atIndex:0];
            [enc setBuffer:L.ctrl_qkv_down_w offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z_3x offset:0 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(192, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar();

            [enc setComputePipelineState:pso_batched_msg_apply_3x_b[M]];
            [enc setBuffer:buf_attn_in offset:0 atIndex:0];
            [enc setBuffer:buf_messages offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z_3x offset:0 atIndex:2];
            [enc setBuffer:L.ctrl_qkv_fg_w offset:0 atIndex:3];
            [enc setBuffer:buf_msg_y_3x offset:0 atIndex:4];
            [enc setBuffer:buf_msg_part_ss offset:0 atIndex:5];
            [enc setBytes:&Q_in length:4 atIndex:6];
            [enc setBytes:&M length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(72, 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar();

            id<MTLBuffer> wn0 = L.full ? L.q_in_norm : L.attn_norm;
            id<MTLBuffer> wn1 = L.full ? L.k_in_norm : L.attn_norm;
            id<MTLBuffer> wn2 = L.full ? L.v_in_norm : L.attn_norm;
            [enc setComputePipelineState:pso_batched_rmsnorm_3x_ss_b];
            [enc setBuffer:buf_msg_y_3x offset:0 atIndex:0];
            [enc setBuffer:buf_msg_part_ss offset:0 atIndex:1];
            [enc setBuffer:wn0 offset:0 atIndex:2];
            [enc setBuffer:wn1 offset:0 atIndex:3];
            [enc setBuffer:wn2 offset:0 atIndex:4];
            [enc setBuffer:buf_q_norm offset:0 atIndex:5];
            [enc setBuffer:buf_k_norm offset:0 atIndex:6];
            [enc setBuffer:buf_v_norm offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(M, 3, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            bar();
        }

        // 3. Weight-reusing Attention QKV Projections -> buf_qkvrg_out [M, 8664]
        if (!L.full && !has_messages) {
            uint32_t N_all = 8600u;
            [enc setComputePipelineState:pso_qkv_single_b[M]];
            [enc setBuffer:buf_q_norm offset:0 atIndex:0];
            [enc setBuffer:L.w_qkvrg_all offset:0 atIndex:1];
            [enc setBuffer:buf_qkvrg_out offset:0 atIndex:2];
            [enc setBytes:&N_all length:4 atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N_all + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            uint32_t n_kv = L.full ? 1056u : 1024u;
            Qkv3Params qp{6552u, n_kv, kHidden};
            [enc setComputePipelineState:pso_qkv_3in_b[M]];
            [enc setBuffer:buf_q_norm offset:0 atIndex:0];
            [enc setBuffer:buf_k_norm offset:0 atIndex:1];
            [enc setBuffer:buf_v_norm offset:0 atIndex:2];
            [enc setBuffer:L.w_qkvrg_all offset:0 atIndex:3];
            if (!L.full) {
                [enc setBuffer:L.w_qkvrg_all offset:6552 * kHidden * 2 atIndex:4];
                [enc setBuffer:L.w_qkvrg_all offset:7576 * kHidden * 2 atIndex:5];
            } else {
                [enc setBuffer:L.w_k_all offset:0 atIndex:4];
                [enc setBuffer:L.w_v_all offset:0 atIndex:5];
            }
            [enc setBuffer:buf_qkvrg_out offset:0 atIndex:6];
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc setBytes:&bp length:sizeof(bp) atIndex:8];
            uint32_t ntg = (6552u + 2u * n_kv + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        bar();

        // 4 & 5. Super-Fused KV SConv + Conv History + Q/Rel Prep
        {
            SuperKvQRelParams skp{pos_start, vc.kv_cap, L.full ? 1u : 0u, L.full ? 1056u : 1024u,
                                  kQkClip, kRelClip, kLogFloor, kLogAlpha, kRmsEps};
            [enc setComputePipelineState:pso_super_kv_q_rel_b];
            [enc setBuffer:buf_qkvrg_out offset:0 atIndex:0];
            [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
            [enc setBuffer:L.v_sconv_w offset:0 atIndex:2];
            [enc setBuffer:vc.conv_k offset:0 atIndex:3];
            [enc setBuffer:vc.conv_v offset:0 atIndex:4];
            [enc setBuffer:vc.conv_k_hist offset:0 atIndex:5];
            [enc setBuffer:vc.conv_v_hist offset:0 atIndex:6];
            [enc setBuffer:vc.k_cache offset:0 atIndex:7];
            [enc setBuffer:vc.v_cache offset:0 atIndex:8];
            [enc setBuffer:L.q_l2_scale offset:0 atIndex:9];
            [enc setBuffer:L.rel_l2_scale offset:0 atIndex:10];
            [enc setBuffer:L.rel_proj offset:0 atIndex:11];
            [enc setBuffer:buf_q_ready offset:0 atIndex:12];
            [enc setBuffer:buf_rel_bias offset:0 atIndex:13];
            [enc setBytes:&skp length:sizeof(skp) atIndex:14];
            [enc setBytes:&bp length:sizeof(bp) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(16u + 24u * M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        bar();

        // 6. Strided Fast FlashAttention Decode (0-ULP matching M==1 nsplits!)
        {
            uint32_t eff_k = L.full ? (pos_start + M) : std::min<uint32_t>(pos_start + M, kSwaWindow);
            uint32_t nsplits = 4;
            if (eff_k > 16384) nsplits = 32;
            else if (eff_k > 4096) nsplits = 16;
            else if (eff_k > 1024) nsplits = 8;
            AttnParams ap{M, pos_start, vc.kv_cap, L.full ? 0u : 1u, L.full ? 0u : kSwaWindow, nsplits, kAttnScale};
            uint32_t qstride = 8664u;
            [enc setComputePipelineState:pso_attn_decode_fast_strided];
            [enc setBuffer:buf_q_ready offset:0 atIndex:0];
            [enc setBuffer:vc.k_cache offset:0 atIndex:1];
            [enc setBuffer:vc.v_cache offset:0 atIndex:2];
            [enc setBuffer:buf_rel_bias offset:0 atIndex:3];
            [enc setBuffer:buf_qkvrg_out offset:0 atIndex:4];
            [enc setBuffer:buf_attn_out offset:0 atIndex:5];
            [enc setBuffer:buf_split_out offset:0 atIndex:6];
            [enc setBuffer:buf_split_ml offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc setBytes:&qstride length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(nsplits, kNumHeads, M) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();

            if (nsplits > 1) {
                [enc setComputePipelineState:pso_attn_reduce_strided];
                [enc setBuffer:buf_split_out offset:0 atIndex:0];
                [enc setBuffer:buf_split_ml offset:0 atIndex:1];
                [enc setBuffer:buf_qkvrg_out offset:0 atIndex:2];
                [enc setBuffer:buf_attn_out offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBytes:&qstride length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar();
            }
        }

        // 7. Weight-reusing O-Proj + Post-Attention SConv + Conv History
        {
            OProjSconvParams op{kHidden, kQDim, L.block_boundary ? 0u : 1u};
            [enc setComputePipelineState:pso_o_proj_post_sconv_b[M]];
            [enc setBuffer:buf_attn_out offset:0 atIndex:0];
            [enc setBuffer:L.w_o offset:0 atIndex:1];
            [enc setBuffer:L.attn_sconv_w offset:0 atIndex:2];
            [enc setBuffer:vc.conv_attn offset:0 atIndex:3];
            [enc setBuffer:vc.conv_attn_hist offset:0 atIndex:4];
            [enc setBuffer:buf_h offset:0 atIndex:5];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:6];
            [enc setBytes:&op length:sizeof(op) atIndex:7];
            [enc setBytes:&M length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        bar();
        if (L.block_boundary) num_blocks += 1;

        // 8. MLP DepthAttention (+ MessageGate if has_messages) -> buf_mlp_norm[M, 2304]
        if (!has_messages) {
            SuperEntryParams sep{num_blocks, 1u, kHidden, max_chunk, 0u, kDepthScale, kRmsEps};
            [enc setComputePipelineState:pso_super_mlp_entry_288_b];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
            [enc setBuffer:buf_h offset:0 atIndex:1];
            [enc setBuffer:buf_block_states offset:0 atIndex:2];
            [enc setBuffer:L.mlp_res_q offset:0 atIndex:3];
            [enc setBuffer:L.mlp_norm offset:0 atIndex:4];
            [enc setBuffer:buf_mlp_norm offset:0 atIndex:5];
            [enc setBytes:&sep length:sizeof(sep) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            bar();
        } else {
            SuperEntryParams sep{num_blocks, 1u, kHidden, max_chunk, 0u, kDepthScale, kRmsEps};
            [enc setComputePipelineState:pso_super_mlp_entry_msg_288_b];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
            [enc setBuffer:buf_block_states offset:0 atIndex:1];
            [enc setBuffer:L.mlp_res_q offset:0 atIndex:2];
            [enc setBuffer:buf_messages offset:0 atIndex:3];
            [enc setBuffer:buf_mlp_in offset:0 atIndex:4];
            [enc setBuffer:buf_msg_cat offset:0 atIndex:5];
            [enc setBytes:&sep length:sizeof(sep) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            bar();

            [enc setComputePipelineState:pso_msg_down_1x_b[M]];
            [enc setBuffer:buf_msg_cat offset:0 atIndex:0];
            [enc setBuffer:L.ctrl[3].down_w offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z offset:0 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar();

            [enc setComputePipelineState:pso_msg_apply_1x_b[M]];
            [enc setBuffer:buf_mlp_in offset:0 atIndex:0];
            [enc setBuffer:buf_messages offset:0 atIndex:1];
            [enc setBuffer:buf_msg_z offset:0 atIndex:2];
            [enc setBuffer:L.ctrl_mlp_fg_w offset:0 atIndex:3];
            [enc setBuffer:buf_msg_y offset:0 atIndex:4];
            [enc setBuffer:buf_msg_part_ss offset:0 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(72, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar();

            [enc setComputePipelineState:pso_rmsnorm_1x_ss_b];
            [enc setBuffer:buf_msg_y offset:0 atIndex:0];
            [enc setBuffer:buf_msg_part_ss offset:0 atIndex:1];
            [enc setBuffer:L.mlp_norm offset:0 atIndex:2];
            [enc setBuffer:buf_mlp_norm offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            bar();
        }

        // 9 & 10. Weight-reusing Router + 3-Queue (q1/q2/q4) Concurrent MoE w13/w2 + Post-MLP SConv!
        {
            float rscale = kRouteScale;
            [enc setComputePipelineState:pso_moe_router_wide_b[M]];
            [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
            [enc setBuffer:L.router_w offset:0 atIndex:1];
            [enc setBuffer:L.router_bias offset:0 atIndex:2];
            [enc setBuffer:buf_router_logits offset:0 atIndex:3];
            [enc setBytes:&M length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar();

            [enc setComputePipelineState:pso_moe_select_dedup_b];
            [enc setBuffer:buf_router_logits offset:0 atIndex:0];
            [enc setBuffer:buf_top_idx offset:0 atIndex:1];
            [enc setBuffer:buf_top_w offset:0 atIndex:2];
            [enc setBuffer:buf_u1_e offset:0 atIndex:3];
            [enc setBuffer:buf_u1_slot offset:0 atIndex:4];
            [enc setBuffer:buf_unique_e offset:0 atIndex:5];
            [enc setBuffer:buf_exp_count offset:0 atIndex:6];
            [enc setBuffer:buf_exp_slots offset:0 atIndex:7];
            [enc setBuffer:buf_num_unique offset:0 atIndex:8];
            [enc setBytes:&M length:4 atIndex:9];
            [enc setBytes:&rscale length:4 atIndex:10];
            [enc setBuffer:buf_mlp_norm offset:0 atIndex:11];
            [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();

            if (!L.mxfp8) {
                // Concurrent w13 in LPT order: q4 -> q2 -> q1 (heaviest first, tiny q1 backfills tail!)
                if (M == 1) {
                    [enc setComputePipelineState:pso_moe_w13_nvfp4_q1];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_moe_w13_nvfp4_q4];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_unique_e offset:0 atIndex:1];
                    [enc setBuffer:buf_exp_count offset:0 atIndex:2];
                    [enc setBuffer:buf_exp_slots offset:0 atIndex:3];
                    [enc setBuffer:L.w13_q offset:0 atIndex:4];
                    [enc setBuffer:L.w13_s offset:0 atIndex:5];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:6];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w13_nvfp4_q3];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_unique_e offset:64 * 4 atIndex:1];
                    [enc setBuffer:buf_exp_slots offset:256 * 4 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w13_nvfp4_q2];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_u1_e offset:64 * 4 atIndex:1];
                    [enc setBuffer:buf_u1_slot offset:64 * 4 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w13_nvfp4_q1];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                bar();

                // Concurrent w2 in LPT order: q4 -> q2 -> q1
                if (M == 1) {
                    [enc setComputePipelineState:pso_moe_w2_nvfp4_q1];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:2];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:6];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_moe_w2_nvfp4_q4];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_unique_e offset:0 atIndex:2];
                    [enc setBuffer:buf_exp_count offset:0 atIndex:3];
                    [enc setBuffer:buf_exp_slots offset:0 atIndex:4];
                    [enc setBuffer:L.w2_q offset:0 atIndex:5];
                    [enc setBuffer:L.w2_s offset:0 atIndex:6];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:7];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_nvfp4_q3];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_unique_e offset:64 * 4 atIndex:2];
                    [enc setBuffer:buf_exp_slots offset:256 * 4 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:6];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_nvfp4_q2];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_e offset:64 * 4 atIndex:2];
                    [enc setBuffer:buf_u1_slot offset:64 * 4 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:6];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_nvfp4_q1];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:2];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:6];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                bar();
            } else {
                // Concurrent MXFP8 w13 in LPT order: q4 -> q2 -> q1
                if (M == 1) {
                    [enc setComputePipelineState:pso_moe_w13_mxfp8_q1];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_moe_w13_mxfp8_q4];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_unique_e offset:0 atIndex:1];
                    [enc setBuffer:buf_exp_count offset:0 atIndex:2];
                    [enc setBuffer:buf_exp_slots offset:0 atIndex:3];
                    [enc setBuffer:L.w13_q offset:0 atIndex:4];
                    [enc setBuffer:L.w13_s offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w13_mxfp8_q3];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_unique_e offset:64 * 4 atIndex:1];
                    [enc setBuffer:buf_exp_slots offset:256 * 4 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w13_mxfp8_q2];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_u1_e offset:64 * 4 atIndex:1];
                    [enc setBuffer:buf_u1_slot offset:64 * 4 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w13_mxfp8_q1];
                    [enc setBuffer:buf_mlp_norm_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:2];
                    [enc setBuffer:L.w13_q offset:0 atIndex:3];
                    [enc setBuffer:L.w13_s offset:0 atIndex:4];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                bar();

                // Concurrent MXFP8 w2 in LPT order: q4 -> q2 -> q1
                if (M == 1) {
                    [enc setComputePipelineState:pso_moe_w2_mxfp8_q1];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:2];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(144, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_moe_w2_mxfp8_q4];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_unique_e offset:0 atIndex:2];
                    [enc setBuffer:buf_exp_count offset:0 atIndex:3];
                    [enc setBuffer:buf_exp_slots offset:0 atIndex:4];
                    [enc setBuffer:L.w2_q offset:0 atIndex:5];
                    [enc setBuffer:L.w2_s offset:0 atIndex:6];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_mxfp8_q3];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_unique_e offset:64 * 4 atIndex:2];
                    [enc setBuffer:buf_exp_slots offset:256 * 4 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_mxfp8_q2];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_e offset:64 * 4 atIndex:2];
                    [enc setBuffer:buf_u1_slot offset:64 * 4 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:pso_moe_w2_mxfp8_q1];
                    [enc setBuffer:buf_moe_act_f32 offset:0 atIndex:0];
                    [enc setBuffer:buf_top_w offset:0 atIndex:1];
                    [enc setBuffer:buf_u1_e offset:0 atIndex:2];
                    [enc setBuffer:buf_u1_slot offset:0 atIndex:3];
                    [enc setBuffer:L.w2_q offset:0 atIndex:4];
                    [enc setBuffer:L.w2_s offset:0 atIndex:5];
                    [enc setBuffer:buf_moe_partial offset:0 atIndex:6];
                    [enc dispatchThreadgroupsWithIndirectBuffer:buf_num_unique indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                bar();
            }

            [enc setComputePipelineState:pso_post_mlp_sconv_reduce_b];
            [enc setBuffer:buf_moe_partial offset:0 atIndex:0];
            [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:1];
            [enc setBuffer:vc.conv_mlp offset:0 atIndex:2];
            [enc setBuffer:vc.conv_mlp_hist offset:0 atIndex:3];
            [enc setBuffer:buf_res_f32 offset:0 atIndex:4];
            [enc setBuffer:buf_h offset:0 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(kHidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            bar();
        }
    }

    // Run 1 single-CB 48-visit verify forward pass for M tokens (2 <= M <= 8),
    // outputting argmax token for every position m=0..M-1 (or exact GPU nuclei when sample_inv_temp > 0)!
    void forward_verify_batch(const int32_t* tokens, uint32_t M, int32_t* out_next_toks, bool capture_mtp, float sample_inv_temp = 0.0f) {
        @autoreleasepool {
            std::memcpy(buf_tokens.contents, tokens, M * sizeof(int32_t));
            uint32_t pos_start = seq_pos;
            uint32_t D = kHidden;
            float eps = kRmsEps;
            const bool is_conc = (M > 1);

            id<MTLCommandBuffer> cb0 = [queue commandBufferWithUnretainedReferences];
            id<MTLCommandBuffer> cb  = cb0;
            id<MTLComputeCommandEncoder> enc = is_conc
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
            auto bar = [&]() {
                if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            };

            auto gpu_copy = [&](id<MTLBuffer> src, size_t src_off, id<MTLBuffer> dst, size_t dst_off, size_t nbytes) {
                uint32_t nu32 = uint32_t(nbytes / 4);
                [enc setComputePipelineState:pso_copy_u32];
                [enc setBuffer:src offset:src_off atIndex:0];
                [enc setBuffer:dst offset:dst_off atIndex:1];
                [enc setBytes:&nu32 length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nu32, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(nu32, 256), 1, 1)];
            };

            [enc setComputePipelineState:pso_embed_rmsnorm];
            [enc setBuffer:buf_tokens offset:0 atIndex:0];
            [enc setBuffer:w_embed offset:0 atIndex:1];
            [enc setBuffer:w_embed_norm offset:0 atIndex:2];
            [enc setBuffer:buf_h offset:0 atIndex:3];
            [enc setBytes:&D length:4 atIndex:4];
            [enc setBytes:&eps length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
            bar();

            uint32_t num_blocks = 0;
            int visit_idx = 0;

            for (int lid = 0; lid < 6; ++lid) {
                if (capture_mtp && visit_idx == 5) enc_capture_mtp(enc, buf_h, M, 0);
                enc_layer_verify_b(enc, lid, visit_idx++, M, pos_start, num_blocks, false, is_conc);
            }
            gpu_copy(buf_h, 0, buf_prelude_h, 0, size_t(M) * kHidden * 2);
            // Early-commit Prelude CB (~0.08 ms CPU encode) so GPU starts immediately while CPU encodes remaining 42 visits!
            [enc endEncoding];
            [cb0 commit];
            cb = [queue commandBufferWithUnretainedReferences];
            enc = is_conc
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];

            for (int pass = 0; pass < 3; ++pass) {
                if (pass > 0) {
                    [enc setComputePipelineState:pso_loop_pass_reset_288_b];
                    [enc setBuffer:buf_block_states offset:size_t(2) * max_chunk * kHidden * 4 atIndex:0];
                    [enc setBuffer:buf_prelude_h offset:0 atIndex:1];
                    [enc setBuffer:buf_h offset:0 atIndex:2];
                    [enc setBuffer:buf_msg_bank_block offset:0 atIndex:3];
                    [enc setBuffer:buf_msg_bank_part offset:0 atIndex:4];
                    [enc setBytes:&eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                    bar();
                    num_blocks = 1;
                }
                for (int loop_i = 0; loop_i < 12; ++loop_i) {
                    int lid = 6 + loop_i;
                    if (capture_mtp && visit_idx == 23) enc_capture_mtp(enc, buf_h, M, 1);
                    else if (capture_mtp && visit_idx == 41) enc_capture_mtp(enc, buf_h, M, 2);
                    enc_layer_verify_b(enc, lid, visit_idx++, M, pos_start, num_blocks, pass > 0, is_conc);
                }
            }

            for (int lid = 18; lid < 24; ++lid) {
                enc_layer_verify_b(enc, lid, visit_idx++, M, pos_start, num_blocks, false, is_conc);
            }

            // Final depth attention + final norm for ALL M tokens!
            {
                SuperEntryParams sep{num_blocks, 1u, kHidden, max_chunk, 2u, kDepthScale, kRmsEps};
                [enc setComputePipelineState:pso_super_mlp_entry_288_b];
                [enc setBuffer:buf_res_f32 offset:0 atIndex:0];
                [enc setBuffer:buf_h offset:0 atIndex:1];
                [enc setBuffer:buf_block_states offset:0 atIndex:2];
                [enc setBuffer:w_out_query offset:0 atIndex:3];
                [enc setBuffer:w_final_norm offset:0 atIndex:4];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:5];
                [enc setBytes:&sep length:sizeof(sep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                bar();
            }
            if (capture_mtp) enc_capture_mtp(enc, buf_mlp_norm, M, 3);

            // Experiment V2: Use scalar lm_head_argmax_b for M <= 4 (0 extra barriers),
            // and 0-ULP Hardware simdgroup_half8x8 Native BF16 LM Head + Exact FP32 Top-8 Argmax for M >= 5 (-0.53 ms)!
            LmHeadParams lmp{kVocabUnpad, kHidden, kFinalCap, M};
            if (sample_inv_temp > 0.0f) {
                ensure_sample_buffers();
                enc_sample_lm_head(enc, M, sample_inv_temp, is_conc);
            } else if (M <= 4u) {
                uint32_t ntg_lm = (kVocabUnpad + 7u) / 8u;
                [enc setComputePipelineState:pso_lm_head_argmax_b[M]];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                [enc setBuffer:w_unembed offset:0 atIndex:1];
                [enc setBuffer:buf_part_val offset:0 atIndex:2];
                [enc setBuffer:buf_part_idx offset:0 atIndex:3];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ntg_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar();

                [enc setComputePipelineState:pso_argmax_final_b];
                [enc setBuffer:buf_part_val offset:0 atIndex:0];
                [enc setBuffer:buf_part_idx offset:0 atIndex:1];
                [enc setBuffer:buf_out_tok offset:0 atIndex:2];
                [enc setBytes:&ntg_lm length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_target_prep_f16];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:0];
                [enc setBuffer:buf_lm_x_f16 offset:0 atIndex:1];
                [enc setBytes:&M length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                [enc setComputePipelineState:pso_target_lm_top2_b[M]];
                [enc setBuffer:buf_lm_x_f16 offset:0 atIndex:0];
                [enc setBuffer:w_unembed offset:0 atIndex:1];
                [enc setBuffer:buf_part_val offset:0 atIndex:2];
                [enc setBuffer:buf_part_idx offset:0 atIndex:3];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1001u, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
                bar();

                [enc setComputePipelineState:pso_target_lm_exact_argmax];
                [enc setBuffer:buf_part_val offset:0 atIndex:0];
                [enc setBuffer:buf_part_idx offset:0 atIndex:1];
                [enc setBuffer:buf_mlp_norm offset:0 atIndex:2];
                [enc setBuffer:w_unembed offset:0 atIndex:3];
                [enc setBuffer:buf_out_tok offset:0 atIndex:4];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal GPU error in verify_batch: ") +
                    (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
            }


            seq_pos += M;
            if (out_next_toks && sample_inv_temp <= 0.0f) {
                std::memcpy(out_next_toks, buf_out_tok.contents, M * sizeof(int32_t));
            }
        }
    }

    // Zero-CB UMA rollback of all 48x4 conv states to accepted token index `accept_slot` (0..M-1)
    // and seq_pos = base_pos + accept_slot + 1! Takes ~20 microseconds on Apple Silicon UMA!
    void rollback_conv_to_slot(uint32_t base_pos, uint32_t accept_slot, uint32_t M) {
        seq_pos = base_pos + accept_slot + 1;
        if (accept_slot + 1 == M) return; // All M tokens accepted -> conv states are already exact!
        const size_t kv_bytes = 3 * kKvDim * 2;
        const size_t h_bytes  = 3 * kHidden * 2;
        for (int v = 0; v < int(kNumVisits); ++v) {
            VisitCache& vc = caches[v];
            std::memcpy(vc.conv_k.contents,
                        static_cast<const uint8_t*>(vc.conv_k_hist.contents) + accept_slot * kv_bytes, kv_bytes);
            std::memcpy(vc.conv_v.contents,
                        static_cast<const uint8_t*>(vc.conv_v_hist.contents) + accept_slot * kv_bytes, kv_bytes);
            std::memcpy(vc.conv_attn.contents,
                        static_cast<const uint8_t*>(vc.conv_attn_hist.contents) + accept_slot * h_bytes, h_bytes);
            std::memcpy(vc.conv_mlp.contents,
                        static_cast<const uint8_t*>(vc.conv_mlp_hist.contents) + accept_slot * h_bytes, h_bytes);
        }
    }

    void enc_draft_update_ctx_kv(id<MTLComputeCommandEncoder> enc, uint32_t T, bool skip_local) {
        if (use_dflash2) enc_dflash2_update_ctx_kv(enc, T, skip_local);
        else             enc_dspark_update_ctx_kv(enc, T, skip_local);
    }

    void draft_step(int32_t anchor, uint32_t ctx_update_len, uint32_t count, int32_t* out_draft_toks, float* out_draft_conf = nullptr) {
        if (use_dflash2) dflash2_draft_step(anchor, ctx_update_len, count, out_draft_toks, out_draft_conf);
        else             dspark_draft_step(anchor, ctx_update_len, count, out_draft_toks, out_draft_conf);
    }

    // DFlash 2 Context KV Update (Batched All-5-Layer Q8_0: ONLY 4 kernel launches total!)
    void enc_dflash2_update_ctx_kv(id<MTLComputeCommandEncoder> enc, uint32_t T, bool skip_local) {
        if (!use_dflash2 || T == 0) return;
        if (skip_local) {
            for (int i = 0; i < 5; ++i) df2_caches[i].kv_pos += T;
            return;
        }
        // 1. target_hidden = rmsnorm(buf_mtp_hidden[T, 9216] @ fc_q8.T, hidden_norm)
        {
            DFlash2GemmParams gp{T, kHidden, 4u * kHidden};
            if (T <= 8u) {
                [enc setComputePipelineState:pso_df2_gemm_t8_q8];
                [enc setBuffer:buf_mtp_hidden offset:0 atIndex:0];
                [enc setBuffer:df2_fc_q8 offset:0 atIndex:1];
                [enc setBuffer:df2_fc_sc offset:0 atIndex:2];
                [enc setBuffer:buf_df2_ctx_raw offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_df2_gemm_pf_q8];
                [enc setBuffer:buf_mtp_hidden offset:0 atIndex:0];
                [enc setBuffer:df2_fc_q8 offset:0 atIndex:1];
                [enc setBuffer:df2_fc_sc offset:0 atIndex:2];
                [enc setBuffer:buf_df2_ctx_raw offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64u, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        float eps = kRmsEps;
        [enc setComputePipelineState:pso_df2_rmsnorm];
        [enc setBuffer:buf_df2_ctx_raw offset:0 atIndex:0];
        [enc setBuffer:df2_hidden_norm offset:0 atIndex:1];
        [enc setBuffer:buf_df2_ctx offset:0 atIndex:2];
        [enc setBytes:&eps length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

        // 2. ALL 5 layers context KV projection in 1 SINGLE Q8_0 GEMM (N = 10240, K = 2304)!
        {
            DFlash2GemmParams gp{T, 10240u, kHidden};
            if (T <= 8u) {
                [enc setComputePipelineState:pso_df2_gemm_t8_q8];
                [enc setBuffer:buf_df2_ctx offset:0 atIndex:0];
                [enc setBuffer:df2_all_kv_q8 offset:0 atIndex:1];
                [enc setBuffer:df2_all_kv_sc offset:0 atIndex:2];
                [enc setBuffer:buf_df2_kv_raw offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(10240u / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_df2_gemm_pf_q8];
                [enc setBuffer:buf_df2_ctx offset:0 atIndex:0];
                [enc setBuffer:df2_all_kv_q8 offset:0 atIndex:1];
                [enc setBuffer:df2_all_kv_sc offset:0 atIndex:2];
                [enc setBuffer:buf_df2_kv_raw offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(10240u / 64u, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 3. ALL 5 layers k_norm + RoPE(10k) + ring write in 1 SINGLE kernel launch!
        DFlash2CtxKvParams ckp{T, df2_caches[0].kv_pos, 2048u, kRmsEps};
        [enc setComputePipelineState:pso_df2_ctx_knorm_rope_all5];
        [enc setBuffer:buf_df2_kv_raw offset:0 atIndex:0];
        [enc setBuffer:df2_k_norm_all offset:0 atIndex:1];
        [enc setBuffer:df2_k_cache_all offset:0 atIndex:2];
        [enc setBuffer:df2_v_cache_all offset:0 atIndex:3];
        [enc setBytes:&ckp length:sizeof(ckp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, T, 5) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        for (int i = 0; i < 5; ++i) df2_caches[i].kv_pos += T;
    }

    // Single-Command-Buffer DFlash 2 Draft Step:
    //   1. Optionally updates 5-layer SWA-2048 context KV with `ctx_update_len` accepted tokens
    //   2. Runs 5 bidirectional Block-8 layers with 2-tap grouped dynamic causal convs
    //   3. Runs exact BF16 raw-unary LM head Top-16 + Rank-256 Candidate Path Selector -> out_draft_toks[0..count-1]!
    void dflash2_draft_step(
        int32_t anchor, uint32_t ctx_update_len, uint32_t count,
        int32_t* out_draft_toks, float* out_draft_conf = nullptr,
        float sample_inv_temp = 0.0f, float sample_top_p = 1.0f, uint64_t rng_seed = 0,
        int32_t* out_q_ids = nullptr, float* out_q_probs = nullptr
    ) {
        @autoreleasepool {
            static_cast<int32_t*>(buf_df2_toks.contents)[0] = anchor;

            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (ctx_update_len > 0) {
                enc_dflash2_update_ctx_kv(enc, ctx_update_len, false);
            }

            // 1. Fused Block-8 Embed ([anchor, 200056*7]) + Layer-0 Input RMSNorm!
            DFlash2EmbedParams ep{anchor, 200056, df2_use_embed_norm, kRmsEps};
            [enc setComputePipelineState:pso_df2_embed_in_norm8];
            [enc setBuffer:w_embed offset:0 atIndex:0];
            [enc setBuffer:w_embed_norm offset:0 atIndex:1];
            [enc setBuffer:df2_layers[0].in_norm offset:0 atIndex:2];
            [enc setBuffer:buf_df2_res offset:0 atIndex:3];
            [enc setBuffer:buf_df2_norm offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

            float eps = kRmsEps;
            const float attn_scale = 1.0f / std::sqrt(float(kHeadDim));

            // 2. 5 Bidirectional SWA-2048 Block-8 Layers (Q8_0 weights + Fused Conv KP+Pre!)
            const size_t lay_kv_stride = size_t(kNumKvHeads) * 2048u * kHeadDim * 2;
            for (int i = 0; i < 5; ++i) {
                DFlash2LayerWeights& DL = df2_layers[i];
                DFlash2Cache& dc = df2_caches[i];

                // 2a+2b. FUSED FP16-MMA attention_conv kernel_projection + pre-conv (72 TGs x 2 groups!)
                [enc setComputePipelineState:pso_df2_fused_conv_kp_pre];
                [enc setBuffer:buf_df2_norm offset:0 atIndex:0];
                [enc setBuffer:DL.attn_conv_kp offset:0 atIndex:1];
                [enc setBuffer:DL.attn_conv_base offset:0 atIndex:2];
                [enc setBuffer:buf_df2_dyn offset:0 atIndex:3];
                [enc setBuffer:buf_df2_conv offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(72, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 2c. QKV proj Q8_0 [8, 2304] -> [8, 6144]
                {
                    DFlash2GemmParams gp{8u, 6144u, kHidden};
                    [enc setComputePipelineState:pso_df2_gemm_t8_q8];
                    [enc setBuffer:buf_df2_conv offset:0 atIndex:0];
                    [enc setBuffer:DL.w_qkv_q8 offset:0 atIndex:1];
                    [enc setBuffer:DL.w_qkv_sc offset:0 atIndex:2];
                    [enc setBuffer:buf_df2_qkv offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(6144u / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 2d. Q/K RMSNorm(128) + RoPE (theta = 10000.0)
                [enc setComputePipelineState:pso_df2_qk_rope8];
                [enc setBuffer:buf_df2_qkv offset:0 atIndex:0];
                [enc setBuffer:DL.q_norm offset:0 atIndex:1];
                [enc setBuffer:DL.k_norm offset:0 atIndex:2];
                [enc setBuffer:buf_df2_q offset:0 atIndex:3];
                [enc setBuffer:buf_df2_k offset:0 atIndex:4];
                [enc setBytes:&dc.kv_pos length:4 atIndex:5];
                [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(40, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // 2e. Bidirectional SWA-2048 GQA-4 Shared-KV MMA FlashAttention (32 queries share KV!)
                uint32_t eff_k = std::min<uint32_t>(dc.kv_pos, 2048u) + 8u;
                uint32_t ns = df2_attn_ns;
                if (ns == 0u) {
                    if (eff_k <= 64u)        ns = 1u;
                    else if (eff_k <= 256u)  ns = 4u;
                    else if (eff_k <= 1024u) ns = 8u;
                    else                     ns = 12u;
                }
                DFlash2AttnParams ap{dc.kv_pos, dc.kv_cap, 2048u, ns, attn_scale};
                [enc setComputePipelineState:pso_df2_attn_mma8];
                [enc setBuffer:buf_df2_q offset:0 atIndex:0];
                [enc setBuffer:df2_k_cache_all offset:size_t(i) * lay_kv_stride atIndex:1];
                [enc setBuffer:df2_v_cache_all offset:size_t(i) * lay_kv_stride atIndex:2];
                [enc setBuffer:buf_df2_k offset:0 atIndex:3];
                [enc setBuffer:buf_df2_qkv offset:0 atIndex:4];
                [enc setBuffer:buf_df2_attn_out offset:0 atIndex:5];
                [enc setBuffer:buf_df2_part_out offset:0 atIndex:6];
                [enc setBuffer:buf_df2_part_ml offset:0 atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(ns, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (ns > 1u) {
                    [enc setComputePipelineState:pso_df2_attn_reduce8];
                    [enc setBuffer:buf_df2_part_out offset:0 atIndex:0];
                    [enc setBuffer:buf_df2_part_ml offset:0 atIndex:1];
                    [enc setBuffer:buf_df2_attn_out offset:0 atIndex:2];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 2f. O proj Q8_0 [8, 4096] -> [8, 2304]
                {
                    DFlash2GemmParams gp{8u, kHidden, 4096u};
                    [enc setComputePipelineState:pso_df2_gemm_t8_q8];
                    [enc setBuffer:buf_df2_attn_out offset:0 atIndex:0];
                    [enc setBuffer:DL.w_o_q8 offset:0 atIndex:1];
                    [enc setBuffer:DL.w_o_sc offset:0 atIndex:2];
                    [enc setBuffer:buf_df2_sub_out offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 2g. Fused attention_conv post-conv + residual add + post_attention_layernorm!
                [enc setComputePipelineState:pso_df2_dyn_conv_post_add_norm];
                [enc setBuffer:buf_df2_sub_out offset:0 atIndex:0];
                [enc setBuffer:buf_df2_dyn offset:0 atIndex:1];
                [enc setBuffer:DL.attn_conv_base offset:0 atIndex:2];
                [enc setBuffer:buf_df2_res offset:0 atIndex:3];
                [enc setBuffer:DL.post_norm offset:0 atIndex:4];
                [enc setBuffer:buf_df2_norm offset:0 atIndex:5];
                [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                // 2h+2i. FUSED FP16-MMA mlp_conv kernel_projection + pre-conv (72 TGs x 2 groups!)
                [enc setComputePipelineState:pso_df2_fused_conv_kp_pre];
                [enc setBuffer:buf_df2_norm offset:0 atIndex:0];
                [enc setBuffer:DL.mlp_conv_kp offset:0 atIndex:1];
                [enc setBuffer:DL.mlp_conv_base offset:0 atIndex:2];
                [enc setBuffer:buf_df2_dyn offset:0 atIndex:3];
                [enc setBuffer:buf_df2_conv offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(72, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 2j. Fused SwiGLU Gate+Up MLP Q8_0 [8, 2304] -> [8, 6912]
                [enc setComputePipelineState:pso_df2_mlp_swiglu_q8];
                [enc setBuffer:buf_df2_conv offset:0 atIndex:0];
                [enc setBuffer:DL.w_gate_q8 offset:0 atIndex:1];
                [enc setBuffer:DL.w_gate_sc offset:0 atIndex:2];
                [enc setBuffer:DL.w_up_q8 offset:0 atIndex:3];
                [enc setBuffer:DL.w_up_sc offset:0 atIndex:4];
                [enc setBuffer:buf_df2_mlp_act offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(6912u / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 2k. MLP Down proj Q8_0 [8, 6912] -> [8, 2304]
                {
                    DFlash2GemmParams gp{8u, kHidden, 6912u};
                    [enc setComputePipelineState:pso_df2_gemm_t8_q8];
                    [enc setBuffer:buf_df2_mlp_act offset:0 atIndex:0];
                    [enc setBuffer:DL.w_down_q8 offset:0 atIndex:1];
                    [enc setBuffer:DL.w_down_sc offset:0 atIndex:2];
                    [enc setBuffer:buf_df2_sub_out offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 2l. Fused mlp_conv post-conv + residual add + next layer in_norm (or final df2_norm on layer 4)!
                id<MTLBuffer> next_norm = (i < 4) ? df2_layers[i + 1].in_norm : df2_norm;
                [enc setComputePipelineState:pso_df2_dyn_conv_post_add_norm];
                [enc setBuffer:buf_df2_sub_out offset:0 atIndex:0];
                [enc setBuffer:buf_df2_dyn offset:0 atIndex:1];
                [enc setBuffer:DL.mlp_conv_base offset:0 atIndex:2];
                [enc setBuffer:buf_df2_res offset:0 atIndex:3];
                [enc setBuffer:next_norm offset:0 atIndex:4];
                [enc setBuffer:buf_df2_norm offset:0 atIndex:5];
                [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            }

            // 3. Prep X_f16_T[2304, 8] from rows 1..count of final-normed buf_df2_norm
            [enc setComputePipelineState:pso_dspark_prep_f16];
            [enc setBuffer:buf_df2_norm offset:0 atIndex:0];
            [enc setBuffer:buf_df2_x_f16 offset:0 atIndex:1];
            [enc setBytes:&count length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(kHidden / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 4. Draft Raw-Unary LM Head -> Exact BF16 Top-16!
            DFlash2LmParams lmp{kVocabUnpad, count, 200u, 1001u};
            if (df2_use_q4_lm) {
                [enc setComputePipelineState:pso_df2_lm_q4_top4];
                [enc setBuffer:buf_df2_x_f16 offset:0 atIndex:0];
                [enc setBuffer:dspark_lm_q4 offset:0 atIndex:1];
                [enc setBuffer:dspark_lm_sb offset:0 atIndex:2];
                [enc setBuffer:buf_df2_cand_v offset:0 atIndex:3];
                [enc setBuffer:buf_df2_cand_i offset:0 atIndex:4];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1001u, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];

                [enc setComputePipelineState:pso_df2_top32_rescore];
                [enc setBuffer:buf_df2_cand_v offset:0 atIndex:0];
                [enc setBuffer:buf_df2_cand_i offset:0 atIndex:1];
                [enc setBuffer:buf_df2_norm offset:0 atIndex:2];
                [enc setBuffer:w_unembed offset:0 atIndex:3];
                [enc setBuffer:buf_df2_top16_v offset:0 atIndex:4];
                [enc setBuffer:buf_df2_top16_i offset:0 atIndex:5];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_df2_lm_bf16_top16];
                [enc setBuffer:buf_df2_x_f16 offset:0 atIndex:0];
                [enc setBuffer:w_unembed offset:0 atIndex:1];
                [enc setBuffer:buf_df2_cand_v offset:0 atIndex:2];
                [enc setBuffer:buf_df2_cand_i offset:0 atIndex:3];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1001u, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];

                [enc setComputePipelineState:pso_df2_top16_reduce];
                [enc setBuffer:buf_df2_cand_v offset:0 atIndex:0];
                [enc setBuffer:buf_df2_cand_i offset:0 atIndex:1];
                [enc setBuffer:buf_df2_top16_v offset:0 atIndex:2];
                [enc setBuffer:buf_df2_top16_i offset:0 atIndex:3];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 5. Selector hidden projection: buf_df2_norm[8, 2304] -> buf_df2_h_proj[8, 256]
            {
                DFlash2GemmParams gp{8u, 256u, kHidden};
                [enc setComputePipelineState:pso_df2_gemm_t8];
                [enc setBuffer:buf_df2_norm offset:0 atIndex:0];
                [enc setBuffer:df2_sel_hproj offset:0 atIndex:1];
                [enc setBuffer:buf_df2_h_proj offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256u / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // 6. Single-TG Sequential Candidate Path Selector (post-correction softcap = 30.0)
            if (sample_inv_temp > 0.0f) {
                ensure_sample_buffers();
                DFlash2SampleSelectParams ssp{
                    count, kFinalCap, sample_inv_temp, sample_top_p,
                    uint32_t(rng_seed & 0xffffffffull), uint32_t(rng_seed >> 32)
                };
                [enc setComputePipelineState:pso_df2_select_sample];
                [enc setBuffer:buf_df2_top16_v offset:0 atIndex:0];
                [enc setBuffer:buf_df2_top16_i offset:0 atIndex:1];
                [enc setBuffer:buf_df2_h_proj offset:0 atIndex:2];
                [enc setBuffer:df2_sel_pred_cb offset:0 atIndex:3];
                [enc setBuffer:df2_sel_succ_cb offset:0 atIndex:4];
                [enc setBuffer:buf_df2_toks offset:0 atIndex:5];
                [enc setBuffer:buf_df2_conf offset:0 atIndex:6];
                [enc setBuffer:buf_df2_q_ids offset:0 atIndex:7];
                [enc setBuffer:buf_df2_q_probs offset:0 atIndex:8];
                [enc setBytes:&ssp length:sizeof(ssp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                DFlash2SelectParams sp{count, kFinalCap};
                [enc setComputePipelineState:pso_df2_select];
                [enc setBuffer:buf_df2_top16_v offset:0 atIndex:0];
                [enc setBuffer:buf_df2_top16_i offset:0 atIndex:1];
                [enc setBuffer:buf_df2_h_proj offset:0 atIndex:2];
                [enc setBuffer:df2_sel_pred_cb offset:0 atIndex:3];
                [enc setBuffer:df2_sel_succ_cb offset:0 atIndex:4];
                [enc setBuffer:buf_df2_toks offset:0 atIndex:5];
                [enc setBuffer:buf_df2_conf offset:0 atIndex:6];
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal GPU error in dflash2_draft_step: ") +
                                         (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
            }

            const int32_t* dt = static_cast<const int32_t*>(buf_df2_toks.contents);
            for (uint32_t i = 0; i < count; ++i) out_draft_toks[i] = dt[i + 1];
            if (out_draft_conf) {
                std::memcpy(out_draft_conf, buf_df2_conf.contents, count * sizeof(float));
            }
            if (sample_inv_temp > 0.0f && out_q_ids && out_q_probs) {
                std::memcpy(out_q_ids,   buf_df2_q_ids.contents,   size_t(count) * 16u * sizeof(int32_t));
                std::memcpy(out_q_probs, buf_df2_q_probs.contents, size_t(count) * 16u * sizeof(float));
            }
        }
    }

    // ------------------------------------------------------------------------
    // Sprint 4B: Native Metal DSpark Context KV Update + Single-CB Block Draft
    // ------------------------------------------------------------------------

    void enc_dspark_update_ctx_kv(id<MTLComputeCommandEncoder> enc, uint32_t T, bool skip_local) {
        if (!has_mtp || T == 0) return;
        for (int i = 0; i < 3; ++i) {
            DSparkLayerWeights& DL = dspark_layers[i];
            DSparkCache& dc = dspark_caches[i];
            if (skip_local && dc.is_local) {
                dc.kv_pos += T;
                continue;
            }
            DSparkMixParams mp{dspark_alpha[i][0], dspark_alpha[i][1], dspark_alpha[i][2], dspark_alpha[i][3], kRmsEps};
            [enc setComputePipelineState:pso_dspark_mix_norm];
            [enc setBuffer:buf_mtp_hidden offset:0 atIndex:0];
            [enc setBuffer:DL.dflare_norm offset:0 atIndex:1];
            [enc setBuffer:buf_dspark_ctx offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

            if (T <= 8) {
                [enc setComputePipelineState:pso_dspark_ctx_kv_small];
                [enc setBuffer:buf_dspark_ctx offset:0 atIndex:0];
                [enc setBuffer:DL.w_kv_ctx offset:0 atIndex:1];
                [enc setBuffer:buf_dspark_kv_raw offset:0 atIndex:2];
                [enc setBytes:&T length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(2048 / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                enc_gemm(enc, buf_dspark_ctx, 0, DL.w_kv_ctx, 0, buf_dspark_kv_raw, 0, nil, 0, T, 2048, kHidden, false);
            }

            DSparkCtxKvParams ckp{T, dc.kv_pos, dc.kv_cap, dc.is_local ? 1u : 0u, kRmsEps};
            [enc setComputePipelineState:pso_dspark_ctx_knorm_rope];
            [enc setBuffer:buf_dspark_kv_raw offset:0 atIndex:0];
            [enc setBuffer:DL.k_norm_ctx offset:0 atIndex:1];
            [enc setBuffer:dc.k_cache offset:0 atIndex:2];
            [enc setBuffer:dc.v_cache offset:0 atIndex:3];
            [enc setBytes:&ckp length:sizeof(ckp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            dc.kv_pos += T;
        }
        // Save last token's [4, 2304] BF16 hidden state for MarkovHead f_rnn!
        uint32_t nu32 = (4 * kHidden * 2) / 4;
        size_t last_off = size_t(T - 1) * 4 * kHidden * 2;
        [enc setComputePipelineState:pso_copy_u32];
        [enc setBuffer:buf_mtp_hidden offset:last_off atIndex:0];
        [enc setBuffer:buf_mtp_last_hidden offset:0 atIndex:1];
        [enc setBytes:&nu32 length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(nu32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Fused Single-Command-Buffer DSpark Draft Step:
    //   1. Optionally updates draft context KV with `ctx_update_len` (0..8) accepted tokens from buf_mtp_hidden
    //   2. Runs 3 bidirectional Block-8 DraftLayers
    //   3. Runs screened Affine-Q4 draft lm_head (512 slices x Top-8 = 4096 candidates/pos)
    //   4. Runs `count` sequential Folded-BF16 RNN-Markov steps -> writes out_draft_toks[0..count-1]!
    void dspark_draft_step(int32_t anchor, uint32_t ctx_update_len, uint32_t count, int32_t* out_draft_toks, float* out_draft_conf = nullptr) {
        @autoreleasepool {
            static_cast<int32_t*>(buf_dspark_toks.contents)[0] = anchor;

            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Update draft persistent context KV with newly accepted target hidden states
            if (ctx_update_len > 0) {
                enc_dspark_update_ctx_kv(enc, ctx_update_len, false);
            }

            // 2. Build Block-8 input: [embed_norm(embed(anchor)), mask_embed x 7]
            float eps = kRmsEps;
            [enc setComputePipelineState:pso_dspark_embed_block8];
            [enc setBuffer:w_embed offset:0 atIndex:0];
            [enc setBuffer:w_embed_norm offset:0 atIndex:1];
            [enc setBuffer:dspark_mask_embed offset:0 atIndex:2];
            [enc setBuffer:buf_dspark_x offset:0 atIndex:3];
            [enc setBytes:&anchor length:4 atIndex:4];
            [enc setBytes:&eps length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

            // 3. Run 3 DraftLayers
            for (int i = 0; i < 3; ++i) {
                DSparkLayerWeights& DL = dspark_layers[i];
                DSparkCache& dc = dspark_caches[i];
                uint32_t add_res0 = (i == 0) ? 0u : 1u;

                // Input Add + RMSNorm
                [enc setComputePipelineState:pso_dspark_add_rmsnorm8];
                [enc setBuffer:buf_dspark_x offset:0 atIndex:0];
                [enc setBuffer:buf_dspark_res offset:0 atIndex:1];
                [enc setBuffer:DL.in_norm offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_norm offset:0 atIndex:3];
                [enc setBytes:&add_res0 length:4 atIndex:4];
                [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                // QKV projection [8, 5120]
                uint32_t N_qkv = 5120u, K_h = kHidden;
                [enc setComputePipelineState:pso_dspark_gemm8];
                [enc setBuffer:buf_dspark_norm offset:0 atIndex:0];
                [enc setBuffer:DL.w_qkv offset:0 atIndex:1];
                [enc setBuffer:buf_dspark_qkv offset:0 atIndex:2];
                [enc setBytes:&N_qkv length:4 atIndex:3];
                [enc setBytes:&K_h length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N_qkv + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Q/K RMSNorm + Split-Half RoPE at offset = dc.kv_pos
                uint32_t kv_off = dc.kv_pos;
                [enc setComputePipelineState:pso_dspark_qk_rope8];
                [enc setBuffer:buf_dspark_qkv offset:0 atIndex:0];
                [enc setBuffer:DL.q_norm offset:0 atIndex:1];
                [enc setBuffer:DL.k_norm offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_q offset:0 atIndex:3];
                [enc setBuffer:buf_dspark_k offset:0 atIndex:4];
                [enc setBytes:&kv_off length:4 atIndex:5];
                [enc setBytes:&eps length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // Bidirectional FlashAttention (ctx + 8 block tokens, mask=None!)
                uint32_t eff_k = (dc.is_local ? std::min<uint32_t>(dc.kv_pos, kSwaWindow) : dc.kv_pos) + 8u;
                uint32_t ns = 1u;
                if (eff_k > 8192) ns = 16u;
                else if (eff_k > 2048) ns = 8u;
                else if (eff_k > 256) ns = 4u;
                DSparkAttnParams dap{dc.kv_pos, dc.kv_cap, dc.is_local ? 1u : 0u, kSwaWindow, ns, kAttnScale};
                [enc setComputePipelineState:pso_dspark_attn_bidir8];
                [enc setBuffer:buf_dspark_q offset:0 atIndex:0];
                [enc setBuffer:dc.k_cache offset:0 atIndex:1];
                [enc setBuffer:dc.v_cache offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_k offset:0 atIndex:3];
                [enc setBuffer:buf_dspark_qkv offset:0 atIndex:4];
                [enc setBuffer:buf_dspark_attn_out offset:0 atIndex:5];
                [enc setBuffer:buf_split_out offset:0 atIndex:6];
                [enc setBuffer:buf_split_ml offset:0 atIndex:7];
                [enc setBytes:&dap length:sizeof(dap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(ns, kNumHeads, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (ns > 1) {
                    [enc setComputePipelineState:pso_dspark_attn_reduce8];
                    [enc setBuffer:buf_split_out offset:0 atIndex:0];
                    [enc setBuffer:buf_split_ml offset:0 atIndex:1];
                    [enc setBuffer:buf_dspark_attn_out offset:0 atIndex:2];
                    [enc setBytes:&dap length:sizeof(dap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // O-Proj [8, 2304]
                uint32_t N_o = kHidden, K_o = kQDim;
                [enc setComputePipelineState:pso_dspark_gemm8];
                [enc setBuffer:buf_dspark_attn_out offset:0 atIndex:0];
                [enc setBuffer:DL.w_o offset:0 atIndex:1];
                [enc setBuffer:buf_dspark_x offset:0 atIndex:2];
                [enc setBytes:&N_o length:4 atIndex:3];
                [enc setBytes:&K_o length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N_o + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Post-Attention Add + RMSNorm
                uint32_t add_res1 = 1u;
                [enc setComputePipelineState:pso_dspark_add_rmsnorm8];
                [enc setBuffer:buf_dspark_x offset:0 atIndex:0];
                [enc setBuffer:buf_dspark_res offset:0 atIndex:1];
                [enc setBuffer:DL.post_norm offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_norm offset:0 atIndex:3];
                [enc setBytes:&add_res1 length:4 atIndex:4];
                [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                // Fused MLP Gate + Up + SiLU SwiGLU [8, 9216] (simdgroup_float8x8: 16 pairs/TG, 128 threads!)
                [enc setComputePipelineState:pso_dspark_mlp_swiglu8];
                [enc setBuffer:buf_dspark_norm offset:0 atIndex:0];
                [enc setBuffer:DL.w_gate offset:0 atIndex:1];
                [enc setBuffer:DL.w_up offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_mlp_act offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(9216 / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // MLP Down Proj [8, 2304]
                uint32_t N_d = kHidden, K_d = 9216u;
                [enc setComputePipelineState:pso_dspark_gemm8];
                [enc setBuffer:buf_dspark_mlp_act offset:0 atIndex:0];
                [enc setBuffer:DL.w_down offset:0 atIndex:1];
                [enc setBuffer:buf_dspark_x offset:0 atIndex:2];
                [enc setBytes:&N_d length:4 atIndex:3];
                [enc setBytes:&K_d length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N_d + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // 4. Final Draft Norm: norm(x + residual) -> buf_dspark_norm[8, 2304] (we use rows 1..count!)
            {
                uint32_t add_res1 = 1u;
                [enc setComputePipelineState:pso_dspark_add_rmsnorm8];
                [enc setBuffer:buf_dspark_x offset:0 atIndex:0];
                [enc setBuffer:buf_dspark_res offset:0 atIndex:1];
                [enc setBuffer:dspark_norm offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_norm offset:0 atIndex:3];
                [enc setBytes:&add_res1 length:4 atIndex:4];
                [enc setBytes:&eps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            }

            // 5. Hardware simdgroup_half8x8 -> float8x8 Screened Affine-Q4 Draft LM Head (1024 slices x Top-4 = 4096 candidates/pos!)
            {
                [enc setComputePipelineState:pso_dspark_prep_f16];
                [enc setBuffer:buf_dspark_norm offset:0 atIndex:0];
                [enc setBuffer:buf_dspark_x_f16 offset:0 atIndex:1];
                [enc setBytes:&count length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(72, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                DSparkScreenParams sp{kVocabUnpad, count, 200u};
                [enc setComputePipelineState:pso_dspark_lm_q4_screen[count]];
                [enc setBuffer:buf_dspark_x_f16 offset:0 atIndex:0];
                [enc setBuffer:dspark_lm_q4 offset:0 atIndex:1];
                [enc setBuffer:dspark_lm_sb offset:0 atIndex:2];
                [enc setBuffer:dspark_fold_b offset:0 atIndex:3];
                [enc setBuffer:buf_dspark_cand_v offset:0 atIndex:4];
                [enc setBuffer:buf_dspark_cand_i offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            }

            // 6. MarkovHead f_rnn = mix(last_hidden, row=3, markov_dflare) & precompute ctx_rnn[0..count-1, 768]
            {
                DSparkMixParams mp{dspark_alpha[3][0], dspark_alpha[3][1], dspark_alpha[3][2], dspark_alpha[3][3], kRmsEps};
                [enc setComputePipelineState:pso_dspark_mix_norm];
                [enc setBuffer:buf_mtp_last_hidden offset:0 atIndex:0];
                [enc setBuffer:dspark_markov_dflare offset:0 atIndex:1];
                [enc setBuffer:buf_dspark_f_rnn offset:0 atIndex:2];
                [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                [enc setComputePipelineState:pso_dspark_markov_ctx];
                [enc setBuffer:buf_dspark_norm offset:0 atIndex:0];
                [enc setBuffer:buf_dspark_f_rnn offset:0 atIndex:1];
                [enc setBuffer:dspark_rnn_proj_w offset:0 atIndex:2];
                [enc setBuffer:dspark_rnn_proj_b offset:0 atIndex:3];
                [enc setBuffer:buf_dspark_ctx_rnn offset:0 atIndex:4];
                [enc setBytes:&count length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(768 / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // 7. Sequential RNN-Markov + Exact BF16 Screened Scoring (R6.10: fused pick+next_gru -> -6 barriers!)
            float scap = kFinalCap;
            {
                uint32_t si0 = 0u;
                [enc setComputePipelineState:pso_dspark_markov_gru];
                [enc setBuffer:buf_dspark_state offset:0 atIndex:0];
                [enc setBuffer:buf_dspark_latent offset:0 atIndex:1];
                [enc setBuffer:dspark_markov_w1 offset:0 atIndex:2];
                [enc setBuffer:dspark_rnn_proj_w offset:0 atIndex:3];
                [enc setBuffer:buf_dspark_ctx_rnn offset:0 atIndex:4];
                [enc setBuffer:buf_dspark_toks offset:0 atIndex:5];
                [enc setBytes:&si0 length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            for (uint32_t si = 0; si < count; ++si) {
                [enc setComputePipelineState:pso_dspark_markov_score];
                [enc setBuffer:buf_dspark_latent offset:0 atIndex:0];
                [enc setBuffer:dspark_fold_w offset:0 atIndex:1];
                [enc setBuffer:buf_dspark_cand_v offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_cand_i offset:0 atIndex:3];
                [enc setBuffer:buf_dspark_part_v offset:0 atIndex:4];
                [enc setBuffer:buf_dspark_part_t offset:0 atIndex:5];
                [enc setBuffer:buf_dspark_part_s offset:0 atIndex:6];
                [enc setBytes:&si length:4 atIndex:7];
                [enc setBytes:&scap length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                uint32_t do_next = (si + 1u < count) ? 1u : 0u;
                [enc setComputePipelineState:pso_dspark_markov_pick_gru];
                [enc setBuffer:buf_dspark_part_v offset:0 atIndex:0];
                [enc setBuffer:buf_dspark_part_t offset:0 atIndex:1];
                [enc setBuffer:buf_dspark_part_s offset:0 atIndex:2];
                [enc setBuffer:buf_dspark_toks offset:0 atIndex:3];
                [enc setBuffer:buf_dspark_conf offset:0 atIndex:4];
                [enc setBuffer:buf_dspark_state offset:0 atIndex:5];
                [enc setBuffer:buf_dspark_latent offset:0 atIndex:6];
                [enc setBuffer:dspark_markov_w1 offset:0 atIndex:7];
                [enc setBuffer:dspark_rnn_proj_w offset:0 atIndex:8];
                [enc setBuffer:buf_dspark_ctx_rnn offset:0 atIndex:9];
                [enc setBytes:&si length:4 atIndex:10];
                [enc setBytes:&do_next length:4 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal GPU error in dspark_draft_step: ") +
                    (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
            }
            const int32_t* dt = static_cast<const int32_t*>(buf_dspark_toks.contents);
            std::memcpy(out_draft_toks, dt + 1, count * sizeof(int32_t));
            if (out_draft_conf) {
                std::memcpy(out_draft_conf, buf_dspark_conf.contents, count * sizeof(float));
            }
        }
    }

    int32_t prefill_tokens(const int32_t* tokens, int32_t n_tokens, bool write_logits, float* out_logits, float* out_ckpts, bool capture_mtp = false, float sample_inv_temp = 0.0f) {
        int32_t pos = 0;
        int32_t next_tok = 0;
        while (pos < n_tokens) {
            uint32_t m = std::min<uint32_t>(max_chunk, uint32_t(n_tokens - pos));
            bool is_last = (pos + int32_t(m) == n_tokens);
            uint32_t draft_win = use_dflash2 ? 2048u : kSwaWindow;
            bool skip_local = (n_tokens - (pos + int32_t(m)) >= int32_t(draft_win));
            forward_chunk(tokens + pos, m, is_last, is_last && write_logits, &next_tok, out_logits,
                          (is_last ? out_ckpts : nullptr), capture_mtp && has_mtp, skip_local,
                          is_last ? sample_inv_temp : 0.0f);
            pos += int32_t(m);
        }
        return next_tok;
    }

    // Snapshot current engine state as a reusable Hybrid Prefix Cache handle
    InklingPrefixHandle* snapshot_prefix() {
        @autoreleasepool {
            auto* h = new InklingPrefixHandle();
            h->prefix_len = seq_pos;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

            for (int v = 0; v < int(kNumVisits); ++v) {
                VisitCache& vc = caches[v];
                if (!vc.is_full) {
                    // Copy the SWA ring buffer (only 2048 slots * 8 * 128 * 2 = 4 MB per visit -> 160 MB total!)
                    size_t sz = size_t(kNumKvHeads) * vc.kv_cap * kHeadDim * 2;
                    id<MTLBuffer> kb = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                    id<MTLBuffer> vb = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                    [blit copyFromBuffer:vc.k_cache sourceOffset:0 toBuffer:kb destinationOffset:0 size:sz];
                    [blit copyFromBuffer:vc.v_cache sourceOffset:0 toBuffer:vb destinationOffset:0 size:sz];
                    h->swa_snaps.push_back({v, kb, vb});
                }
                id<MTLBuffer> ck = [dev newBufferWithLength:3 * kKvDim * 2  options:MTLResourceStorageModeShared];
                id<MTLBuffer> cv = [dev newBufferWithLength:3 * kKvDim * 2  options:MTLResourceStorageModeShared];
                id<MTLBuffer> ca = [dev newBufferWithLength:3 * kHidden * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> cm = [dev newBufferWithLength:3 * kHidden * 2 options:MTLResourceStorageModeShared];
                [blit copyFromBuffer:vc.conv_k    sourceOffset:0 toBuffer:ck destinationOffset:0 size:3 * kKvDim * 2];
                [blit copyFromBuffer:vc.conv_v    sourceOffset:0 toBuffer:cv destinationOffset:0 size:3 * kKvDim * 2];
                [blit copyFromBuffer:vc.conv_attn sourceOffset:0 toBuffer:ca destinationOffset:0 size:3 * kHidden * 2];
                [blit copyFromBuffer:vc.conv_mlp  sourceOffset:0 toBuffer:cm destinationOffset:0 size:3 * kHidden * 2];
                h->conv_snaps.push_back({ck, cv, ca, cm});
            }
            if (use_dflash2) {
                h->has_mtp = true;
                h->has_dflash2 = true;
                h->df2_kv_pos = df2_caches[0].kv_pos;
                size_t dswa_all_sz = size_t(5) * kNumKvHeads * 2048u * kHeadDim * 2;
                h->df2_swa_k_all = [dev newBufferWithLength:dswa_all_sz options:MTLResourceStorageModeShared];
                h->df2_swa_v_all = [dev newBufferWithLength:dswa_all_sz options:MTLResourceStorageModeShared];
                [blit copyFromBuffer:df2_k_cache_all sourceOffset:0 toBuffer:h->df2_swa_k_all destinationOffset:0 size:dswa_all_sz];
                [blit copyFromBuffer:df2_v_cache_all sourceOffset:0 toBuffer:h->df2_swa_v_all destinationOffset:0 size:dswa_all_sz];
            } else if (has_mtp) {
                h->has_mtp = true;
                for (int i = 0; i < 3; ++i) h->draft_kv_pos[i] = dspark_caches[i].kv_pos;
                size_t dswa_sz = size_t(kNumKvHeads) * kSwaCap * kHeadDim * 2;
                int local_ids[2] = {0, 2};
                for (int j = 0; j < 2; ++j) {
                    DSparkCache& dc = dspark_caches[local_ids[j]];
                    h->draft_swa_k[j] = [dev newBufferWithLength:dswa_sz options:MTLResourceStorageModeShared];
                    h->draft_swa_v[j] = [dev newBufferWithLength:dswa_sz options:MTLResourceStorageModeShared];
                    [blit copyFromBuffer:dc.k_cache sourceOffset:0 toBuffer:h->draft_swa_k[j] destinationOffset:0 size:dswa_sz];
                    [blit copyFromBuffer:dc.v_cache sourceOffset:0 toBuffer:h->draft_swa_v[j] destinationOffset:0 size:dswa_sz];
                }
                h->draft_last_hidden = [dev newBufferWithLength:4 * kHidden * 2 options:MTLResourceStorageModeShared];
                [blit copyFromBuffer:buf_mtp_last_hidden sourceOffset:0 toBuffer:h->draft_last_hidden destinationOffset:0 size:4 * kHidden * 2];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            last_prefix_owner = h;
            return h;
        }
    }

    // Ultra-fast Hybrid Prefix Cache Restore (<0.5 ms! Global layers restored in 0.000 ms!)
    void restore_prefix(InklingPrefixHandle* h) {
        @autoreleasepool {
            if (last_prefix_owner != h) {
                throw std::runtime_error("Global KV cache invalidated by another prefix; re-prepare prefix");
            }
            seq_pos = h->prefix_len;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (const auto& s : h->swa_snaps) {
                VisitCache& vc = caches[s.visit_idx];
                size_t sz = size_t(kNumKvHeads) * vc.kv_cap * kHeadDim * 2;
                [blit copyFromBuffer:s.k_buf sourceOffset:0 toBuffer:vc.k_cache destinationOffset:0 size:sz];
                [blit copyFromBuffer:s.v_buf sourceOffset:0 toBuffer:vc.v_cache destinationOffset:0 size:sz];
            }
            for (int v = 0; v < int(kNumVisits); ++v) {
                VisitCache& vc = caches[v];
                const auto& cs = h->conv_snaps[v];
                [blit copyFromBuffer:cs.ck sourceOffset:0 toBuffer:vc.conv_k    destinationOffset:0 size:3 * kKvDim * 2];
                [blit copyFromBuffer:cs.cv sourceOffset:0 toBuffer:vc.conv_v    destinationOffset:0 size:3 * kKvDim * 2];
                [blit copyFromBuffer:cs.ca sourceOffset:0 toBuffer:vc.conv_attn destinationOffset:0 size:3 * kHidden * 2];
                [blit copyFromBuffer:cs.cm sourceOffset:0 toBuffer:vc.conv_mlp  destinationOffset:0 size:3 * kHidden * 2];
            }
            if (use_dflash2 && h->has_dflash2) {
                for (int i = 0; i < 5; ++i) df2_caches[i].kv_pos = h->df2_kv_pos;
                size_t dswa_all_sz = size_t(5) * kNumKvHeads * 2048u * kHeadDim * 2;
                [blit copyFromBuffer:h->df2_swa_k_all sourceOffset:0 toBuffer:df2_k_cache_all destinationOffset:0 size:dswa_all_sz];
                [blit copyFromBuffer:h->df2_swa_v_all sourceOffset:0 toBuffer:df2_v_cache_all destinationOffset:0 size:dswa_all_sz];
            } else if (has_mtp && h->has_mtp && !h->has_dflash2) {
                for (int i = 0; i < 3; ++i) dspark_caches[i].kv_pos = h->draft_kv_pos[i];
                size_t dswa_sz = size_t(kNumKvHeads) * kSwaCap * kHeadDim * 2;
                int local_ids[2] = {0, 2};
                for (int j = 0; j < 2; ++j) {
                    DSparkCache& dc = dspark_caches[local_ids[j]];
                    [blit copyFromBuffer:h->draft_swa_k[j] sourceOffset:0 toBuffer:dc.k_cache destinationOffset:0 size:dswa_sz];
                    [blit copyFromBuffer:h->draft_swa_v[j] sourceOffset:0 toBuffer:dc.v_cache destinationOffset:0 size:dswa_sz];
                }
                [blit copyFromBuffer:h->draft_last_hidden sourceOffset:0 toBuffer:buf_mtp_last_hidden destinationOffset:0 size:4 * kHidden * 2];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
};

// ============================================================================
// C API Exports
// ============================================================================

extern "C" {

InklingEngine* inkling_create(const char* model_dir, int32_t max_seq_len, int32_t prefill_chunk) {
    try {
        auto* eng = new InklingEngine();
        eng->max_seq_len = (max_seq_len > 0) ? uint32_t(max_seq_len) : 40960u;
        int32_t eff_chunk = prefill_chunk;
        if (const char* pc = std::getenv("INKLING_PF_CHUNK")) eff_chunk = std::atoi(pc);
        eng->max_chunk   = (eff_chunk > 0 && eff_chunk <= 2048) ? uint32_t(eff_chunk) : 2048u;
        std::string shader_entry = "src/kernels/core.metal";
        if (const char* sd = std::getenv("INKLING_SHADER_DIR")) {
            shader_entry = std::string(sd) + "/core.metal";
        }
        eng->init_metal(shader_entry);
        eng->load_weights(model_dir);
        eng->init_caches_and_scratch();
        eng->init_prefill_fp16_packed();
        return eng;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_create] ERROR: %s\n", e.what());
        return nullptr;
    }
}

void inkling_destroy(InklingEngine* eng) {
    delete eng;
}

void inkling_reset_cache(InklingEngine* eng) {
    if (eng) eng->reset_state();
}

int32_t inkling_supports_mtp(InklingEngine* eng) {
    return (eng && eng->has_mtp) ? 1 : 0;
}

void inkling_set_mtp_k(InklingEngine* eng, int32_t k) {
    if (!eng) return;
    if (k < -7) k = -7;
    if (k > 7) k = 7;
    if (k == 0) k = 1;
    eng->mtp_k = k; // >0: adaptive L* up to k; <0: fixed L = -k
}

int32_t inkling_prefill_logits(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits,
    int32_t capture_ckpts,
    float* out_ckpts
) {
    try {
        eng->reset_state();
        eng->prefill_tokens(tokens, n_tokens, true, out_logits, capture_ckpts ? out_ckpts : nullptr);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_prefill_logits] ERROR: %s\n", e.what());
        return -1;
    }
}

int32_t inkling_incremental_logits(
    InklingEngine* eng,
    const int32_t* prefix_tokens,
    int32_t n_prefix,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    float* out_logits
) {
    try {
        eng->reset_state();
        eng->prefill_tokens(prefix_tokens, n_prefix, false, nullptr, nullptr);
        InklingPrefixHandle* snap = eng->snapshot_prefix();
        eng->restore_prefix(snap);
        eng->prefill_tokens(suffix_tokens, n_suffix, true, out_logits, nullptr);
        delete snap;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_incremental_logits] ERROR: %s\n", e.what());
        return -1;
    }
}

static int32_t run_decode_after_prefill(
    InklingEngine* eng,
    int32_t first_tok,
    double prefill_s,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingGenResult* out_res,
    InklingTokenCallback cb = nullptr,
    void* cb_user = nullptr
) {
    out_res->out_tokens[0] = first_tok;
    int32_t gen = 1;
    out_res->prefill_time_s = prefill_s;
    out_res->ttft_s = prefill_s;
    out_res->mean_accepted_tokens = 1.0;
    out_res->draft_steps = 0;
    if (cb && !(stop_on_eos && first_tok == eos_token_id)) {
        cb(&first_tok, 1, cb_user);
    }

    if (max_new_tokens <= 1 || (stop_on_eos && first_tok == eos_token_id)) {
        out_res->num_generated = gen;
        out_res->decode_time_s = 0.0;
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    int32_t cur = first_tok;

    if (!use_mtp || !eng->has_mtp || eng->mtp_k == 0) {
        while (gen < max_new_tokens) {
            int32_t nxt = 0;
            eng->forward_chunk(&cur, 1, true, false, &nxt, nullptr, nullptr, false, false);
            out_res->out_tokens[gen++] = nxt;
            if (stop_on_eos && nxt == eos_token_id) break;
            if (cb) cb(&nxt, 1, cb_user);
            cur = nxt;
        }
    } else {
        // Native Metal DSpark Speculative Decoding with Exact Greedy Rejection Sampling!
        uint32_t pending_ctx = 0; // prefill already updated draft KV up to seq_pos!
        int32_t total_emitted_in_steps = 0;
        int32_t draft_steps = 0;
        int32_t draft_toks[8];
        int32_t verify_in[8];
        int32_t verify_preds[8];

        while (gen < max_new_tokens) {
            int32_t rem = max_new_tokens - gen;
            int32_t k = std::min<int32_t>(std::abs(eng->mtp_k), rem - 1);

            // Clamp verify batch B = k + 1 so no batch crosses FlashAttention nsplits thresholds!
            // Guarantees 100.0% 0-ULP Gate 4 bit-for-bit parity with MTP OFF at all lengths!
            if (k >= 1) {
                uint32_t pos = eng->seq_pos;
                uint32_t B = uint32_t(k) + 1u;
                static constexpr uint32_t kBounds[3] = {1024u, 4096u, 16384u};
                for (uint32_t bnd : kBounds) {
                    if (pos < bnd && pos + B > bnd) {
                        B = bnd - pos;
                    }
                }
                k = int32_t(B) - 1;
            }

            if (k <= 0) {
                // Single-token fallback (only on the very last token or exact nsplits boundary)
                if (pending_ctx > 0) {
                    // Flush pending_ctx into draft KV before advancing with capture_mtp=true!
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        eng->enc_draft_update_ctx_kv(enc, pending_ctx, false);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    pending_ctx = 0;
                }
                int32_t nxt = 0;
                eng->forward_chunk(&cur, 1, true, false, &nxt, nullptr, nullptr, /*capture_mtp=*/true, false);
                out_res->out_tokens[gen++] = nxt;
                if (stop_on_eos && nxt == eos_token_id) break;
                if (cb) cb(&nxt, 1, cb_user);
                cur = nxt;
                continue;
            }

            // 1. Draft k tokens in 1 single Command Buffer (fuses pending_ctx draft KV update!)
            float draft_conf[8] = {};
            eng->draft_step(cur, pending_ctx, uint32_t(k), draft_toks, draft_conf);
            pending_ctx = 0; // draft_step already flushed pending_ctx into draft KV!

            // 2. First-principles confidence-adaptive verify length L* in [0..k] maximizing E[toks] / (T_draft + T_verify[L+1])!
            // 100.0% lossless (Exact Greedy Rejection Sampling on whatever L* is chosen -> Gate 4 exact!)
            int32_t best_L = k;
            if (eng->mtp_k > 0) {
                double kDraftMs = !eng->use_dflash2 ? 3.68 : (eng->seq_pos < 1024u ? 2.80 : 3.00);
                static constexpr double kVerifyDspark[9] = {0.0, 15.8, 20.4, 24.5, 27.0, 29.2, 32.0, 34.0, 36.5};
                static constexpr double kVerifyS1[9]     = {0.0, 14.8, 17.5, 19.6, 21.8, 24.0, 26.0, 27.8, 29.8};
                static constexpr double kVerifyS2[9]     = {0.0, 15.1, 18.0, 19.9, 22.2, 24.4, 26.7, 28.2, 30.8};
                static constexpr double kVerifyS3[9]     = {0.0, 17.2, 20.3, 23.2, 26.5, 29.2, 32.0, 34.8, 37.8};
                const double* kVerifyMs = !eng->use_dflash2 ? kVerifyDspark
                    : (eng->seq_pos < 1024u ? kVerifyS1 : (eng->seq_pos < 8192u ? kVerifyS2 : kVerifyS3));
                double best_rate = 1.0 / (kDraftMs + kVerifyMs[1]); // L = 0 (fallback to M=1)
                best_L = 0;
                double cum_p = 1.0;
                double exp_toks = 1.0;
                for (int32_t L = 1; L <= k; ++L) {
                    double c = double(draft_conf[L - 1]);
                    double p = eng->use_dflash2 ? (0.94 * std::pow(c, 1.70)) : (c * 0.82);
                    if (p > 0.995) p = 0.995;
                    cum_p *= p;
                    exp_toks += cum_p;
                    double rate = exp_toks / (kDraftMs + kVerifyMs[L + 1]);
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_L = L;
                    }
                }
            }

            if (best_L == 0) {
                // Draft confidence too low -> run fast 15ms M=1 exact step instead of wasting batch verify!
                int32_t nxt = 0;
                eng->forward_chunk(&cur, 1, true, false, &nxt, nullptr, nullptr, /*capture_mtp=*/true, false);
                out_res->out_tokens[gen++] = nxt;
                total_emitted_in_steps += 1;
                draft_steps += 1;
                if (stop_on_eos && nxt == eos_token_id) break;
                if (cb) cb(&nxt, 1, cb_user);
                cur = nxt;
                continue;
            }

            // 3. Verify B = best_L + 1 tokens in 1 single Command Buffer
            uint32_t B = uint32_t(best_L) + 1u;
            verify_in[0] = cur;
            for (int32_t j = 0; j < best_L; ++j) verify_in[j + 1] = draft_toks[j];

            uint32_t base_pos = eng->seq_pos;
            eng->forward_verify_batch(verify_in, B, verify_preds, /*capture_mtp=*/true);

            // 4. Exact Greedy Rejection Sampling
            int32_t accepted = 0;
            while (accepted < best_L && draft_toks[accepted] == verify_preds[accepted]) {
                accepted++;
            }

            // 5. Exact ~20us UMA Conv-State & seq_pos Rollback
            eng->rollback_conv_to_slot(base_pos, uint32_t(accepted), B);

            // 5. Emit accepted draft tokens + 1 guaranteed exact bonus token!
            bool hit_eos = false;
            int32_t emit_buf[9];
            int32_t n_emit = 0;
            for (int32_t j = 0; j < accepted && gen < max_new_tokens; ++j) {
                int32_t tok = draft_toks[j];
                out_res->out_tokens[gen++] = tok;
                if (stop_on_eos && tok == eos_token_id) { hit_eos = true; break; }
                emit_buf[n_emit++] = tok;
            }
            int32_t bonus = verify_preds[accepted];
            if (!hit_eos && gen < max_new_tokens) {
                out_res->out_tokens[gen++] = bonus;
                if (stop_on_eos && bonus == eos_token_id) hit_eos = true;
                else emit_buf[n_emit++] = bonus;
            }
            if (cb && n_emit > 0) cb(emit_buf, n_emit, cb_user);

            total_emitted_in_steps += (accepted + 1);
            draft_steps += 1;
            if (hit_eos) break;

            cur = bonus;
            pending_ctx = uint32_t(accepted + 1);
        }

        if (draft_steps > 0) {
            out_res->mean_accepted_tokens = double(total_emitted_in_steps) / double(draft_steps);
            out_res->draft_steps = draft_steps;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    out_res->num_generated = gen;
    out_res->decode_time_s = std::chrono::duration<double>(t1 - t0).count();
    return 0;
}

int32_t inkling_generate_greedy(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingGenResult* out_res
) {
    return inkling_generate_stream(eng, tokens, n_tokens, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, nullptr, nullptr, out_res);
}

int32_t inkling_generate_stream(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
) {
    try {
        eng->reset_state();
        auto t0 = std::chrono::steady_clock::now();
        int32_t first_tok = eng->prefill_tokens(tokens, n_tokens, false, nullptr, nullptr, use_mtp != 0);
        auto t1 = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        return run_decode_after_prefill(eng, first_tok, pf_s, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, out_res, cb, user_data);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_generate_stream] ERROR: %s\n", e.what());
        return -1;
    }
}

InklingPrefixHandle* inkling_prepare_prefix_cache(
    InklingEngine* eng,
    const int32_t* prefix_tokens,
    int32_t n_prefix
) {
    try {
        eng->reset_state();
        eng->prefill_tokens(prefix_tokens, n_prefix, false, nullptr, nullptr, eng->has_mtp);
        return eng->snapshot_prefix();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_prepare_prefix_cache] ERROR: %s\n", e.what());
        return nullptr;
    }
}

InklingPrefixHandle* inkling_extend_prefix_cache(
    InklingEngine* eng,
    InklingPrefixHandle* old_handle,
    const int32_t* delta_tokens,
    int32_t n_delta
) {
    try {
        eng->restore_prefix(old_handle);
        if (n_delta > 0) {
            eng->prefill_tokens(delta_tokens, n_delta, false, nullptr, nullptr, eng->has_mtp);
        }
        return eng->snapshot_prefix();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_extend_prefix_cache] ERROR: %s\n", e.what());
        return nullptr;
    }
}

void inkling_free_prefix_cache(InklingPrefixHandle* handle) {
    delete handle;
}

int32_t inkling_generate_from_prefix(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingGenResult* out_res
) {
    return inkling_generate_from_prefix_stream(eng, handle, suffix_tokens, n_suffix, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, nullptr, nullptr, out_res);
}

int32_t inkling_generate_from_prefix_stream(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
) {
    try {
        eng->restore_prefix(handle);
        auto t0 = std::chrono::steady_clock::now();
        int32_t first_tok = eng->prefill_tokens(suffix_tokens, n_suffix, false, nullptr, nullptr, use_mtp != 0);
        auto t1 = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        return run_decode_after_prefill(eng, first_tok, pf_s, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, out_res, cb, user_data);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_generate_from_prefix_stream] ERROR: %s\n", e.what());
        return -1;
    }
}

static int32_t sample_from_dist(const std::vector<std::pair<int32_t, float>>& dist, std::mt19937_64& rng) {
    if (dist.empty()) return 0;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(rng);
    double acc = 0.0;
    for (const auto& kv : dist) {
        acc += double(kv.second);
        if (u < acc) return kv.first;
    }
    return dist.back().first;
}

static int32_t run_decode_sampled_after_prefill(
    InklingEngine* eng,
    int32_t first_tok,
    double prefill_s,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    std::mt19937_64& rng,
    InklingGenResult* out_res,
    InklingTokenCallback cb = nullptr,
    void* user_data = nullptr
) {
    const float inv_temp = 1.0f / temperature;
    out_res->out_tokens[0] = first_tok;
    int32_t gen = 1;
    out_res->prefill_time_s = prefill_s;
    out_res->ttft_s = prefill_s;
    out_res->mean_accepted_tokens = 1.0;
    out_res->draft_steps = 0;
    if (cb) cb(&first_tok, 1, user_data);

    if (max_new_tokens <= 1 || (stop_on_eos && first_tok == eos_token_id)) {
        out_res->num_generated = gen;
        out_res->decode_time_s = 0.0;
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    int32_t cur = first_tok;
    std::vector<std::pair<int32_t, float>> P[8];
    std::vector<std::pair<int32_t, float>> resid;
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    if (!use_mtp || !eng->has_mtp || !eng->use_dflash2 || eng->mtp_k == 0) {
        while (gen < max_new_tokens) {
            eng->forward_chunk(&cur, 1, true, false, nullptr, nullptr, nullptr, false, false, inv_temp);
            eng->build_exact_target_nucleus(0u, top_p, P[0]);
            int32_t nxt = sample_from_dist(P[0], rng);
            out_res->out_tokens[gen++] = nxt;
            if (cb) cb(&nxt, 1, user_data);
            if (stop_on_eos && nxt == eos_token_id) break;
            cur = nxt;
        }
    } else {
        // Native Metal DFlash 2 + 100% Exact Leviathan Speculative Rejection Sampling!
        // Provably preserves exact target distribution p(x; temperature, top_p) with ZERO bias!
        uint32_t pending_ctx = 0;
        int32_t total_emitted_in_steps = 0;
        int32_t draft_steps = 0;
        int32_t draft_toks[8];
        int32_t verify_in[8];
        int32_t q_ids[7 * 16];
        float   q_probs[7 * 16];

        // Calibrated acceptance exponent for stochastic sampling (where E[acc] = 1 - TV(p,q) > p(top1)!)
        double sample_gamma = 0.85;
        if (const char* sg = std::getenv("INKLING_SAMPLE_GAMMA")) sample_gamma = std::atof(sg);

        while (gen < max_new_tokens) {
            int32_t rem = max_new_tokens - gen;
            int32_t k = std::min<int32_t>(std::abs(eng->mtp_k), rem - 1);

            if (k >= 1) {
                uint32_t pos = eng->seq_pos;
                uint32_t B = uint32_t(k) + 1u;
                static constexpr uint32_t kBounds[3] = {1024u, 4096u, 16384u};
                for (uint32_t bnd : kBounds) {
                    if (pos < bnd && pos + B > bnd) B = bnd - pos;
                }
                k = int32_t(B) - 1;
            }

            if (k <= 0) {
                if (pending_ctx > 0) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        eng->enc_draft_update_ctx_kv(enc, pending_ctx, false);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    pending_ctx = 0;
                }
                eng->forward_chunk(&cur, 1, true, false, nullptr, nullptr, nullptr, /*capture_mtp=*/true, false, inv_temp);
                eng->build_exact_target_nucleus(0u, top_p, P[0]);
                int32_t nxt = sample_from_dist(P[0], rng);
                out_res->out_tokens[gen++] = nxt;
                if (cb) cb(&nxt, 1, user_data);
                if (stop_on_eos && nxt == eos_token_id) break;
                cur = nxt;
                continue;
            }

            // 1. Draft k tokens from exact DFlash 2 (temperature, top_p) autoregressive proposal q(d_1..k)
            float draft_conf[8] = {};
            uint64_t draft_seed = rng();
            eng->dflash2_draft_step(cur, pending_ctx, uint32_t(k), draft_toks, draft_conf,
                                    inv_temp, top_p, draft_seed, q_ids, q_probs);
            pending_ctx = 0;

            // 2. Confidence-adaptive verify length L* maximizing E[toks] / (T_draft + T_verify[L+1])
            int32_t best_L = k;
            if (eng->mtp_k > 0) {
                double kDraftMs = (eng->seq_pos < 1024u ? 2.80 : 3.00);
                static constexpr double kVerifyS1[9] = {0.0, 14.8, 17.5, 19.6, 21.8, 24.0, 26.0, 27.8, 29.8};
                static constexpr double kVerifyS2[9] = {0.0, 15.1, 18.0, 19.9, 22.2, 24.4, 26.7, 28.2, 30.8};
                static constexpr double kVerifyS3[9] = {0.0, 17.2, 20.3, 23.2, 26.5, 29.2, 32.0, 34.8, 37.8};
                const double* kVerifyMs = (eng->seq_pos < 1024u ? kVerifyS1 : (eng->seq_pos < 8192u ? kVerifyS2 : kVerifyS3));
                double best_rate = 1.0 / (kDraftMs + kVerifyMs[1]);
                best_L = 0;
                double cum_p = 1.0, exp_toks = 1.0;
                for (int32_t L = 1; L <= k; ++L) {
                    double c = double(draft_conf[L - 1]);
                    double p = std::min(0.995, 0.94 * std::pow(std::max(1e-4, c), sample_gamma));
                    cum_p *= p;
                    exp_toks += cum_p;
                    double rate = exp_toks / (kDraftMs + kVerifyMs[L + 1]);
                    if (rate > best_rate) { best_rate = rate; best_L = L; }
                }
            }

            if (best_L == 0) {
                eng->forward_chunk(&cur, 1, true, false, nullptr, nullptr, nullptr, /*capture_mtp=*/true, false, inv_temp);
                eng->build_exact_target_nucleus(0u, top_p, P[0]);
                int32_t nxt = sample_from_dist(P[0], rng);
                out_res->out_tokens[gen++] = nxt;
                if (cb) cb(&nxt, 1, user_data);
                total_emitted_in_steps += 1;
                draft_steps += 1;
                if (stop_on_eos && nxt == eos_token_id) break;
                cur = nxt;
                continue;
            }

            // 3. Verify B = best_L + 1 tokens & extract exact target (temp, top_p) nuclei on GPU!
            uint32_t B = uint32_t(best_L) + 1u;
            verify_in[0] = cur;
            for (int32_t j = 0; j < best_L; ++j) verify_in[j + 1] = draft_toks[j];

            uint32_t base_pos = eng->seq_pos;
            eng->forward_verify_batch(verify_in, B, nullptr, /*capture_mtp=*/true, inv_temp);
            for (uint32_t m = 0; m < B; ++m) {
                eng->build_exact_target_nucleus(m, top_p, P[m]);
            }

            // 4. 100% Exact Leviathan Speculative Rejection Sampling!
            int32_t accepted = 0;
            int32_t bonus = 0;
            bool rejected = false;
            for (int32_t j = 0; j < best_L; ++j) {
                int32_t d = draft_toks[j];
                double p_d = 0.0;
                for (const auto& kv : P[j]) {
                    if (kv.first == d) { p_d = double(kv.second); break; }
                }
                double q_d = 0.0;
                const int32_t* qid = q_ids + j * 16;
                const float*   qpr = q_probs + j * 16;
                for (int c = 0; c < 16; ++c) {
                    if (qid[c] == d && qpr[c] > 0.0f) { q_d = double(qpr[c]); break; }
                }
                double u = uni(rng);
                if (q_d > 0.0 && u * q_d <= p_d) {
                    accepted++;
                } else {
                    // Reject at j: sample exact residual norm(max(0, P_j(x) - Q_j(x)))!
                    resid.clear();
                    resid.reserve(P[j].size());
                    double r_sum = 0.0;
                    for (const auto& kv : P[j]) {
                        double qx = 0.0;
                        for (int c = 0; c < 16; ++c) {
                            if (qid[c] == kv.first && qpr[c] > 0.0f) { qx = double(qpr[c]); break; }
                        }
                        double diff = double(kv.second) - qx;
                        if (diff > 0.0) {
                            resid.emplace_back(kv.first, float(diff));
                            r_sum += diff;
                        }
                    }
                    if (r_sum > 1e-12) {
                        float inv_r = float(1.0 / r_sum);
                        for (auto& kv : resid) kv.second *= inv_r;
                        bonus = sample_from_dist(resid, rng);
                    } else {
                        bonus = sample_from_dist(P[j], rng);
                    }
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sample_from_dist(P[best_L], rng);
            }

            // 5. Exact ~20us UMA Conv-State & seq_pos Rollback
            eng->rollback_conv_to_slot(base_pos, uint32_t(accepted), B);

            bool hit_eos = false;
            int32_t batch_start = gen;
            for (int32_t j = 0; j < accepted && gen < max_new_tokens; ++j) {
                int32_t tok = draft_toks[j];
                out_res->out_tokens[gen++] = tok;
                if (stop_on_eos && tok == eos_token_id) { hit_eos = true; break; }
            }
            if (!hit_eos && gen < max_new_tokens) {
                out_res->out_tokens[gen++] = bonus;
                if (stop_on_eos && bonus == eos_token_id) hit_eos = true;
            }
            if (cb && gen > batch_start) {
                cb(out_res->out_tokens + batch_start, gen - batch_start, user_data);
            }
            total_emitted_in_steps += (accepted + 1);
            draft_steps += 1;
            if (hit_eos) break;

            cur = bonus;
            pending_ctx = uint32_t(accepted + 1);
        }

        if (draft_steps > 0) {
            out_res->mean_accepted_tokens = double(total_emitted_in_steps) / double(draft_steps);
            out_res->draft_steps = draft_steps;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    out_res->num_generated = gen;
    out_res->decode_time_s = std::chrono::duration<double>(t1 - t0).count();
    return 0;
}

int32_t inkling_generate_sampled(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingGenResult* out_res
) {
    if (temperature <= 0.0f) {
        return inkling_generate_greedy(eng, tokens, n_tokens, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, out_res);
    }
    try {
        eng->reset_state();
        std::mt19937_64 rng(seed);
        const float inv_temp = 1.0f / temperature;
        auto t0 = std::chrono::steady_clock::now();
        eng->prefill_tokens(tokens, n_tokens, false, nullptr, nullptr, use_mtp != 0, inv_temp);
        std::vector<std::pair<int32_t, float>> dist0;
        eng->build_exact_target_nucleus(0u, top_p, dist0);
        int32_t first_tok = sample_from_dist(dist0, rng);
        auto t1 = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        return run_decode_sampled_after_prefill(eng, first_tok, pf_s, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, temperature, top_p, rng, out_res);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_generate_sampled] ERROR: %s\n", e.what());
        return -1;
    }
}

int32_t inkling_generate_from_prefix_sampled(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingGenResult* out_res
) {
    if (temperature <= 0.0f) {
        return inkling_generate_from_prefix(eng, handle, suffix_tokens, n_suffix, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, out_res);
    }
    try {
        eng->restore_prefix(handle);
        std::mt19937_64 rng(seed);
        const float inv_temp = 1.0f / temperature;
        auto t0 = std::chrono::steady_clock::now();
        eng->prefill_tokens(suffix_tokens, n_suffix, false, nullptr, nullptr, use_mtp != 0, inv_temp);
        std::vector<std::pair<int32_t, float>> dist0;
        eng->build_exact_target_nucleus(0u, top_p, dist0);
        int32_t first_tok = sample_from_dist(dist0, rng);
        auto t1 = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        return run_decode_sampled_after_prefill(eng, first_tok, pf_s, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, temperature, top_p, rng, out_res);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_generate_from_prefix_sampled] ERROR: %s\n", e.what());
        return -1;
    }
}

int32_t inkling_generate_sampled_stream(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
) {
    if (temperature <= 0.0f) {
        return inkling_generate_stream(eng, tokens, n_tokens, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, cb, user_data, out_res);
    }
    try {
        eng->reset_state();
        std::mt19937_64 rng(seed);
        const float inv_temp = 1.0f / temperature;
        auto t0 = std::chrono::steady_clock::now();
        eng->prefill_tokens(tokens, n_tokens, false, nullptr, nullptr, use_mtp != 0, inv_temp);
        std::vector<std::pair<int32_t, float>> dist0;
        eng->build_exact_target_nucleus(0u, top_p, dist0);
        int32_t first_tok = sample_from_dist(dist0, rng);
        auto t1 = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        return run_decode_sampled_after_prefill(eng, first_tok, pf_s, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, temperature, top_p, rng, out_res, cb, user_data);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_generate_sampled_stream] ERROR: %s\n", e.what());
        return -1;
    }
}

int32_t inkling_generate_from_prefix_sampled_stream(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
) {
    if (temperature <= 0.0f) {
        return inkling_generate_from_prefix_stream(eng, handle, suffix_tokens, n_suffix, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, cb, user_data, out_res);
    }
    try {
        eng->restore_prefix(handle);
        std::mt19937_64 rng(seed);
        const float inv_temp = 1.0f / temperature;
        auto t0 = std::chrono::steady_clock::now();
        eng->prefill_tokens(suffix_tokens, n_suffix, false, nullptr, nullptr, use_mtp != 0, inv_temp);
        std::vector<std::pair<int32_t, float>> dist0;
        eng->build_exact_target_nucleus(0u, top_p, dist0);
        int32_t first_tok = sample_from_dist(dist0, rng);
        auto t1 = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        return run_decode_sampled_after_prefill(eng, first_tok, pf_s, max_new_tokens, use_mtp, stop_on_eos, eos_token_id, temperature, top_p, rng, out_res, cb, user_data);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[inkling_generate_from_prefix_sampled_stream] ERROR: %s\n", e.what());
        return -1;
    }
}

void inkling_get_mem_stats(InklingEngine* eng, InklingMemStats* out_stats) {
    if (!eng || !out_stats) return;
    out_stats->gpu_active_gb = double(eng->dev.currentAllocatedSize) / 1e9;
    out_stats->gpu_peak_gb   = double(std::max(eng->peak_bytes, size_t(eng->dev.currentAllocatedSize))) / 1e9;
}

void inkling_profile_decode(
    InklingEngine* eng,
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    int32_t n_decode_steps,
    InklingProfileStats* out_prof
) {
    std::memset(out_prof, 0, sizeof(*out_prof));
    eng->reset_state();
    int32_t cur = eng->prefill_tokens(prompt_tokens, n_prompt, false, nullptr, nullptr);
    for (int i = 0; i < 2; ++i) eng->forward_chunk(&cur, 1, true, false, &cur);

    // 1) Measure full end-to-end single-CB decode time
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_decode_steps; ++i) {
        eng->forward_chunk(&cur, 1, true, false, &cur);
    }
    auto t1 = std::chrono::steady_clock::now();
    out_prof->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, n_decode_steps);
    out_prof->steps = n_decode_steps;

    // 2) Zero-CB-overhead DRAM-cold GPU bucket profiler (1 single CB per bucket across all 48 visits!)
    @autoreleasepool {
        auto time_bucket = [&](auto&& encode_all_visits, int reps = 3) -> double {
            double total_ms = 0.0;
            for (int r = 0; r < reps; ++r) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_all_visits(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                total_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            return total_ms / reps;
        };

        std::vector<int> v_lid(48);
        std::vector<bool> v_msg(48);
        std::vector<uint32_t> v_nb(48);
        {
            int vi = 0;
            uint32_t nb = 0;
            for (int lid = 0; lid < 6; ++lid) {
                v_lid[vi] = lid; v_msg[vi] = false; v_nb[vi] = nb;
                if (eng->layers[lid].block_boundary) nb++;
                vi++;
            }
            for (int pass = 0; pass < 3; ++pass) {
                if (pass > 0) nb = 1;
                for (int loop_i = 0; loop_i < 12; ++loop_i) {
                    int lid = 6 + loop_i;
                    v_lid[vi] = lid; v_msg[vi] = (pass > 0); v_nb[vi] = nb;
                    if (eng->layers[lid].block_boundary) nb++;
                    vi++;
                }
            }
            for (int lid = 18; lid < 24; ++lid) {
                v_lid[vi] = lid; v_msg[vi] = false; v_nb[vi] = nb;
                if (eng->layers[lid].block_boundary) nb++;
                vi++;
            }
        }

        // Populate valid distinct top-8 expert IDs (0..7) so MoE kernels hit real DRAM weights without OOB
        {
            uint32_t* tidx = static_cast<uint32_t*>(eng->buf_top_idx.contents);
            float* tw = static_cast<float*>(eng->buf_top_w.contents);
            for (int k = 0; k < 8; ++k) { tidx[k] = k * 13; tw[k] = 0.125f; }
        }
        uint32_t pos_start = eng->seq_pos > 0 ? (eng->seq_pos - 1) : 0;
        float rscale = kRouteScale;

        // Bucket 1: attn_proj (all 48 visits)
        out_prof->attn_proj_ms = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                bool has_messages = v_msg[vi];
                if (!L.full && !has_messages) {
                    eng->enc_gemm(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 0, eng->buf_qkvrg_out, 0, nil, 0, 1, 8600, kHidden, false);
                } else {
                    uint32_t n_kv = L.full ? 1056u : 1024u;
                    Qkv3Params qp{6552u, n_kv, kHidden};
                    [enc setComputePipelineState:eng->pso_bf16_gemv_qkv_3in];
                    [enc setBuffer:eng->buf_q_norm offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_k_norm offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_v_norm offset:0 atIndex:2];
                    [enc setBuffer:L.w_qkvrg_all offset:0 atIndex:3];
                    if (!L.full) {
                        [enc setBuffer:L.w_qkvrg_all offset:6552 * kHidden * 2 atIndex:4];
                        [enc setBuffer:L.w_qkvrg_all offset:7576 * kHidden * 2 atIndex:5];
                    } else {
                        [enc setBuffer:L.w_k_all offset:0 atIndex:4];
                        [enc setBuffer:L.w_v_all offset:0 atIndex:5];
                    }
                    [enc setBuffer:eng->buf_qkvrg_out offset:0 atIndex:6];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:7];
                    uint32_t ntg = (6552u + 2u * n_kv + 7u) / 8u;
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });

        // Bucket 2: attn_core (measure super_kv_q_rel alone, fast_attn ns=1/2/4/8, and gqa3 ns=1/2/4/8/16!)
        double kv_q_rel_only = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                VisitCache& vc = eng->caches[vi];
                SuperKvQRelParams skp{pos_start, vc.kv_cap, L.full ? 1u : 0u, L.full ? 1056u : 1024u,
                                      kQkClip, kRelClip, kLogFloor, kLogAlpha, kRmsEps};
                [enc setComputePipelineState:eng->pso_super_kv_q_rel];
                [enc setBuffer:eng->buf_qkvrg_out offset:0 atIndex:0];
                [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
                [enc setBuffer:L.v_sconv_w offset:0 atIndex:2];
                [enc setBuffer:vc.conv_k offset:0 atIndex:3];
                [enc setBuffer:vc.conv_v offset:0 atIndex:4];
                [enc setBuffer:vc.k_cache offset:0 atIndex:5];
                [enc setBuffer:vc.v_cache offset:0 atIndex:6];
                [enc setBuffer:L.q_l2_scale offset:0 atIndex:7];
                [enc setBuffer:L.rel_l2_scale offset:0 atIndex:8];
                [enc setBuffer:L.rel_proj offset:0 atIndex:9];
                [enc setBuffer:eng->buf_q_ready offset:0 atIndex:10];
                [enc setBuffer:eng->buf_rel_bias offset:0 atIndex:11];
                [enc setBytes:&skp length:sizeof(skp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        auto bench_attn_only = [&](bool use_gqa3, uint32_t nsplits) -> double {
            return time_bucket([&](id<MTLComputeCommandEncoder> enc) {
                for (int vi = 0; vi < 48; ++vi) {
                    const LayerWeights& L = eng->layers[v_lid[vi]];
                    VisitCache& vc = eng->caches[vi];
                    AttnParams ap{1, pos_start, vc.kv_cap, L.full ? 0u : 1u, L.full ? 0u : kSwaWindow, nsplits, kAttnScale};
                    [enc setComputePipelineState:(use_gqa3 ? eng->pso_attn_decode_gqa3 : eng->pso_attn_decode_fast)];
                    [enc setBuffer:eng->buf_q_ready offset:0 atIndex:0];
                    [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                    [enc setBuffer:vc.v_cache offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_rel_bias offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_qkvrg_out offset:6528*2 atIndex:4];
                    [enc setBuffer:eng->buf_qkvrg_out offset:3456*2 atIndex:5];
                    [enc setBuffer:eng->buf_attn_out offset:0 atIndex:6];
                    [enc setBuffer:eng->buf_split_out offset:0 atIndex:7];
                    [enc setBuffer:eng->buf_split_ml offset:0 atIndex:8];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(nsplits, use_gqa3 ? kNumKvHeads : kNumHeads, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (nsplits > 1) {
                        [enc setComputePipelineState:eng->pso_attn_split_reduce];
                        [enc setBuffer:eng->buf_split_out offset:0 atIndex:0];
                        [enc setBuffer:eng->buf_split_ml offset:0 atIndex:1];
                        [enc setBuffer:eng->buf_qkvrg_out offset:3456*2 atIndex:2];
                        [enc setBuffer:eng->buf_attn_out offset:0 atIndex:3];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
            });
        };
        double fast_ns1 = bench_attn_only(false, 1);
        double fast_ns2 = bench_attn_only(false, 2);
        double fast_ns4 = bench_attn_only(false, 4);
        double fast_ns8 = bench_attn_only(false, 8);
        out_prof->attn_core_ms = kv_q_rel_only + fast_ns4;

        // Bucket 3: o_proj + post_sconv (576-TG wide)
        out_prof->o_proj_ms = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                VisitCache& vc = eng->caches[vi];
                OProjSconvParams op{kHidden, kQDim, L.block_boundary ? 0u : 1u};
                [enc setComputePipelineState:eng->pso_o_proj_post_sconv_wide];
                [enc setBuffer:eng->buf_attn_out offset:0 atIndex:0];
                [enc setBuffer:L.w_o offset:0 atIndex:1];
                [enc setBuffer:L.attn_sconv_w offset:0 atIndex:2];
                [enc setBuffer:vc.conv_attn offset:0 atIndex:3];
                [enc setBuffer:eng->buf_h offset:0 atIndex:4];
                [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:5];
                [enc setBytes:&op length:sizeof(op) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });

        // Bucket 4: moe_router (wide 64-TG pre-scored!)
        out_prof->moe_router_ms = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (v_msg[vi]) {
                    [enc setComputePipelineState:eng->pso_moe_router_from_y];
                    [enc setBuffer:eng->buf_msg_y offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_msg_part_ss offset:0 atIndex:1];
                    [enc setBuffer:L.mlp_norm offset:0 atIndex:2];
                    [enc setBuffer:L.router_w offset:0 atIndex:3];
                    [enc setBuffer:L.router_bias offset:0 atIndex:4];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:5];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_moe_router_wide];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:L.router_w offset:0 atIndex:1];
                    [enc setBuffer:L.router_bias offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });

        // Bucket 5: moe_w13 (A/B: 2304-TG prescored vs 1152-TG uint4 prescored vs plain!)
        out_prof->moe_w13_ms = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (!L.mxfp8) {
                    [enc setComputePipelineState:eng->pso_moe_w13_nvfp4_2304];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:3];
                    [enc setBuffer:L.w13_q offset:0 atIndex:4];
                    [enc setBuffer:L.w13_s offset:0 atIndex:5];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:6];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:7];
                    [enc setBytes:&rscale length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 4, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_moe_w13_mxfp8_prescored];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:3];
                    [enc setBuffer:L.w13_q offset:0 atIndex:4];
                    [enc setBuffer:L.w13_s offset:0 atIndex:5];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:6];
                    [enc setBytes:&rscale length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 8, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });
        double w13_1152 = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (!L.mxfp8) {
                    [enc setComputePipelineState:eng->pso_moe_w13_nvfp4_1152_u4];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:3];
                    [enc setBuffer:L.w13_q offset:0 atIndex:4];
                    [enc setBuffer:L.w13_s offset:0 atIndex:5];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:6];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:7];
                    [enc setBytes:&rscale length:4 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 8, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_moe_w13_mxfp8_prescored];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:3];
                    [enc setBuffer:L.w13_q offset:0 atIndex:4];
                    [enc setBuffer:L.w13_s offset:0 atIndex:5];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:6];
                    [enc setBytes:&rscale length:4 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 8, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });
        double w13_plain = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (!L.mxfp8) {
                    [enc setComputePipelineState:eng->pso_moe_w13_nvfp4];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:1];
                    [enc setBuffer:L.w13_q offset:0 atIndex:2];
                    [enc setBuffer:L.w13_s offset:0 atIndex:3];
                    [enc setBuffer:L.w13_gs offset:0 atIndex:4];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 4, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_moe_w13_mxfp8];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:1];
                    [enc setBuffer:L.w13_q offset:0 atIndex:2];
                    [enc setBuffer:L.w13_s offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kInterDim / 8, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });

        // Bucket 6: moe_w2 + post_sconv (A/B: 576-TG uint2 vs 288-TG uint4!)
        double w2_u4 = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                VisitCache& vc = eng->caches[vi];
                if (!L.mxfp8) {
                    [enc setComputePipelineState:eng->pso_moe_w2_nvfp4_u4_sconv];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
                    [enc setBuffer:L.w2_q offset:0 atIndex:3];
                    [enc setBuffer:L.w2_s offset:0 atIndex:4];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:5];
                    [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:6];
                    [enc setBuffer:vc.conv_mlp offset:0 atIndex:7];
                    [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:8];
                    [enc setBuffer:eng->buf_h offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_moe_w2_mxfp8_fast_sconv];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
                    [enc setBuffer:L.w2_q offset:0 atIndex:3];
                    [enc setBuffer:L.w2_s offset:0 atIndex:4];
                    [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:5];
                    [enc setBuffer:vc.conv_mlp offset:0 atIndex:6];
                    [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:7];
                    [enc setBuffer:eng->buf_h offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        });
        double w2_576 = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                VisitCache& vc = eng->caches[vi];
                if (!L.mxfp8) {
                    [enc setComputePipelineState:eng->pso_moe_w2_nvfp4_fast_sconv];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
                    [enc setBuffer:L.w2_q offset:0 atIndex:3];
                    [enc setBuffer:L.w2_s offset:0 atIndex:4];
                    [enc setBuffer:L.w2_gs offset:0 atIndex:5];
                    [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:6];
                    [enc setBuffer:vc.conv_mlp offset:0 atIndex:7];
                    [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:8];
                    [enc setBuffer:eng->buf_h offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_moe_w2_mxfp8_fast_sconv];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_top_idx offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_top_w offset:0 atIndex:2];
                    [enc setBuffer:L.w2_q offset:0 atIndex:3];
                    [enc setBuffer:L.w2_s offset:0 atIndex:4];
                    [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:5];
                    [enc setBuffer:vc.conv_mlp offset:0 atIndex:6];
                    [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:7];
                    [enc setBuffer:eng->buf_h offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        });
        out_prof->moe_w2_ms = w2_u4;

        // Bucket 7: ctrl + norms (new E2b batched MessageGate!)
        double ctrl_nomsg_ms = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                if (v_msg[vi]) continue;
                int lid = v_lid[vi];
                const LayerWeights& L = eng->layers[lid];
                uint32_t K_in = (lid == 0) ? 0u : v_nb[vi];
                uint32_t Q_in = L.full ? 3u : 1u;
                SuperEntryParams sep{K_in, Q_in, kHidden, eng->max_chunk, L.block_boundary ? 1u : 0u, kDepthScale, kRmsEps};
                [enc setComputePipelineState:eng->pso_super_attn_entry_288];
                [enc setBuffer:eng->buf_h offset:0 atIndex:0];
                [enc setBuffer:eng->buf_block_states offset:0 atIndex:1];
                [enc setBuffer:(L.attn_res_q ? L.attn_res_q : eng->buf_h) offset:0 atIndex:2];
                [enc setBuffer:(L.full ? L.q_in_norm : L.attn_norm) offset:0 atIndex:3];
                [enc setBuffer:(L.full ? L.k_in_norm : L.attn_norm) offset:0 atIndex:4];
                [enc setBuffer:(L.full ? L.v_in_norm : L.attn_norm) offset:0 atIndex:5];
                [enc setBuffer:eng->buf_q_norm offset:0 atIndex:6];
                [enc setBuffer:eng->buf_k_norm offset:0 atIndex:7];
                [enc setBuffer:eng->buf_v_norm offset:0 atIndex:8];
                [enc setBytes:&sep length:sizeof(sep) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                uint32_t nb_mlp = v_nb[vi] + (L.block_boundary ? 1u : 0u);
                SuperEntryParams mep{nb_mlp, 1u, kHidden, eng->max_chunk, 0u, kDepthScale, kRmsEps};
                [enc setComputePipelineState:eng->pso_super_mlp_entry_288];
                [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:0];
                [enc setBuffer:eng->buf_h offset:0 atIndex:1];
                [enc setBuffer:eng->buf_block_states offset:0 atIndex:2];
                [enc setBuffer:L.mlp_res_q offset:0 atIndex:3];
                [enc setBuffer:L.mlp_norm offset:0 atIndex:4];
                [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:5];
                [enc setBytes:&mep length:sizeof(mep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            }
        });
        double ctrl_msg_ms = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                if (!v_msg[vi]) continue;
                int lid = v_lid[vi];
                const LayerWeights& L = eng->layers[lid];
                uint32_t Q_in = L.full ? 3u : 1u;
                SuperEntryParams sep{v_nb[vi], Q_in, kHidden, eng->max_chunk, L.block_boundary ? 1u : 0u, kDepthScale, kRmsEps};
                [enc setComputePipelineState:eng->pso_super_msg_attn_entry_288];
                [enc setBuffer:eng->buf_h offset:0 atIndex:0];
                [enc setBuffer:eng->buf_block_states offset:0 atIndex:1];
                [enc setBuffer:L.attn_res_q offset:0 atIndex:2];
                [enc setBuffer:eng->buf_msg_bank_block offset:0 atIndex:3];
                [enc setBuffer:eng->buf_msg_bank_part offset:0 atIndex:4];
                [enc setBuffer:eng->w_msg_q[lid - 6] offset:0 atIndex:5];
                [enc setBuffer:eng->buf_attn_in offset:0 atIndex:6];
                [enc setBuffer:eng->buf_messages offset:0 atIndex:7];
                [enc setBuffer:eng->buf_msg_cat_3x offset:0 atIndex:8];
                [enc setBytes:&sep length:sizeof(sep) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                [enc setComputePipelineState:eng->pso_batched_msg_down_3x];
                [enc setBuffer:eng->buf_msg_cat_3x offset:0 atIndex:0];
                [enc setBuffer:L.ctrl_qkv_down_w offset:0 atIndex:1];
                [enc setBuffer:eng->buf_msg_z_3x offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(96, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:eng->pso_batched_msg_apply_3x];
                [enc setBuffer:eng->buf_attn_in offset:0 atIndex:0];
                [enc setBuffer:eng->buf_messages offset:0 atIndex:1];
                [enc setBuffer:eng->buf_msg_z_3x offset:0 atIndex:2];
                [enc setBuffer:L.ctrl_qkv_fg_w offset:0 atIndex:3];
                [enc setBuffer:eng->buf_msg_y_3x offset:0 atIndex:4];
                [enc setBuffer:eng->buf_msg_part_ss offset:0 atIndex:5];
                [enc setBytes:&Q_in length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(36, 3, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t nb_mlp = v_nb[vi] + (L.block_boundary ? 1u : 0u);
                SuperEntryParams mep{nb_mlp, 1u, kHidden, eng->max_chunk, 0u, kDepthScale, kRmsEps};
                [enc setComputePipelineState:eng->pso_super_mlp_entry_msg_288];
                [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:0];
                [enc setBuffer:eng->buf_block_states offset:0 atIndex:1];
                [enc setBuffer:L.mlp_res_q offset:0 atIndex:2];
                [enc setBuffer:eng->buf_messages offset:0 atIndex:3];
                [enc setBuffer:eng->buf_mlp_in offset:0 atIndex:4];
                [enc setBuffer:eng->buf_msg_cat offset:0 atIndex:5];
                [enc setBytes:&mep length:sizeof(mep) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];

                [enc setComputePipelineState:eng->pso_msg_down_1x];
                [enc setBuffer:eng->buf_msg_cat offset:0 atIndex:0];
                [enc setBuffer:L.ctrl[3].down_w offset:0 atIndex:1];
                [enc setBuffer:eng->buf_msg_z offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:eng->pso_msg_apply_1x];
                [enc setBuffer:eng->buf_mlp_in offset:0 atIndex:0];
                [enc setBuffer:eng->buf_messages offset:0 atIndex:1];
                [enc setBuffer:eng->buf_msg_z offset:0 atIndex:2];
                [enc setBuffer:L.ctrl_mlp_fg_w offset:0 atIndex:3];
                [enc setBuffer:eng->buf_msg_y offset:0 atIndex:4];
                [enc setBuffer:eng->buf_msg_part_ss offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(36, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        out_prof->ctrl_norm_ms = ctrl_nomsg_ms + ctrl_msg_ms;

        // Bucket 8: lm_head
        out_prof->lm_head_ms = time_bucket([&](id<MTLComputeCommandEncoder> enc) {
            uint32_t ntg_lm = (kVocabUnpad + 7) / 8;
            LmHeadParams lmp{kVocabUnpad, kHidden, kFinalCap, 0u};
            [enc setComputePipelineState:eng->pso_lm_head_m1];
            [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:0];
            [enc setBuffer:eng->w_unembed offset:0 atIndex:1];
            [enc setBuffer:eng->buf_logits offset:0 atIndex:2];
            [enc setBuffer:eng->buf_part_val offset:0 atIndex:3];
            [enc setBuffer:eng->buf_part_idx offset:0 atIndex:4];
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:eng->pso_argmax_final];
            [enc setBuffer:eng->buf_part_val offset:0 atIndex:0];
            [enc setBuffer:eng->buf_part_idx offset:0 atIndex:1];
            [enc setBuffer:eng->buf_out_tok offset:0 atIndex:2];
            [enc setBytes:&ntg_lm length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        fprintf(stderr,
            "[PROF DETAIL] pos=%u | kv_q_rel=%.2f | fast_attn: ns1=%.2f ns2=%.2f ns4=%.2f ns8=%.2f | "
            "router=%.2f | w13: 2304=%.2f 1152u4=%.2f plain=%.2f | "
            "ctrl: nomsg288=%.2f msg288=%.2f | o_proj=%.2f w2_u4=%.2f w2_576=%.2f proj=%.2f lm=%.2f\n",
            pos_start, kv_q_rel_only, fast_ns1, fast_ns2, fast_ns4, fast_ns8,
            out_prof->moe_router_ms, out_prof->moe_w13_ms, w13_1152, w13_plain,
            ctrl_nomsg_ms, ctrl_msg_ms, out_prof->o_proj_ms, w2_u4, w2_576,
            out_prof->attn_proj_ms, out_prof->lm_head_ms);
    }
}

void inkling_profile_prefill(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t sim_pos_32k
) {
    @autoreleasepool {
        uint32_t M = std::min<uint32_t>(eng->max_chunk, uint32_t(n_tokens));
        // Warmup + real end-to-end wall-clock chunk time
        eng->reset_state();
        int32_t dummy_tok = 0;
        eng->forward_chunk(tokens, M, true, false, &dummy_tok, nullptr, nullptr, true, false);
        eng->reset_state();
        auto tw0 = std::chrono::steady_clock::now();
        eng->forward_chunk(tokens, M, true, false, &dummy_tok, nullptr, nullptr, true, false);
        auto tw1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        auto time_cb = [&](auto&& fn, bool conc = false, int reps = 2) -> double {
            double tot = 0.0;
            for (int r = 0; r < reps; ++r) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = conc
                    ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                    : [cb computeCommandEncoder];
                fn(cb, enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                tot += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            return tot / reps;
        };

        std::vector<int> v_lid(48);
        std::vector<bool> v_msg(48);
        std::vector<uint32_t> v_nb(48);
        {
            int vi = 0; uint32_t nb = 0;
            for (int lid = 0; lid < 6; ++lid) { v_lid[vi] = lid; v_msg[vi] = false; v_nb[vi] = nb; if (eng->layers[lid].block_boundary) nb++; vi++; }
            for (int pass = 0; pass < 3; ++pass) {
                if (pass > 0) nb = 1;
                for (int li = 0; li < 12; ++li) {
                    int lid = 6 + li;
                    v_lid[vi] = lid; v_msg[vi] = (pass > 0); v_nb[vi] = nb;
                    if (eng->layers[lid].block_boundary) nb++;
                    vi++;
                }
            }
            for (int lid = 18; lid < 24; ++lid) { v_lid[vi] = lid; v_msg[vi] = false; v_nb[vi] = nb; if (eng->layers[lid].block_boundary) nb++; vi++; }
        }

        uint32_t D = kHidden;
        float eps = kRmsEps;
        // 1. Entry + DepthAttn + RMSNorm + MessageGate (all 48 visits: super-fused 288-thread entries + concurrent 3x MsgGates!)
        double t_entry_nomsg = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                uint32_t nb = (v_lid[vi] == 0) ? 0u : std::max(1u, v_nb[vi]);
                uint32_t Q = L.full ? 3u : 1u;
                if (v_lid[vi] == 0) {
                    [enc setComputePipelineState:eng->pso_attn_lid0_entry_pf_576];
                    [enc setBuffer:eng->buf_h offset:0 atIndex:0]; [enc setBuffer:eng->buf_block_states offset:0 atIndex:1];
                    [enc setBuffer:L.attn_norm offset:0 atIndex:2]; [enc setBuffer:eng->buf_q_norm offset:0 atIndex:3];
                    [enc setBytes:&eps length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_unweighted_bf16_f32_reg576];
                    [enc setBuffer:eng->buf_h offset:0 atIndex:0]; [enc setBuffer:eng->buf_normed_res offset:0 atIndex:1];
                    [enc setBytes:&eps length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                    DepthAttnParams dp{nb, Q, D, eng->max_chunk, 0, kDepthScale};
                    [enc setComputePipelineState:(Q == 1u ? eng->pso_depth_attn_pf_q1[nb] : eng->pso_depth_attn_pf_q3[nb])];
                    [enc setBuffer:eng->buf_block_states offset:0 atIndex:0]; [enc setBuffer:eng->buf_normed_res offset:0 atIndex:1];
                    [enc setBuffer:L.attn_res_q offset:0 atIndex:2]; [enc setBuffer:eng->buf_attn_in offset:0 atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                    if (!v_msg[vi]) {
                        if (!L.full) {
                            [enc setComputePipelineState:eng->pso_rmsnorm_f32_bf16_reg576];
                            [enc setBuffer:eng->buf_attn_in offset:0 atIndex:0]; [enc setBuffer:L.attn_norm offset:0 atIndex:1];
                            [enc setBuffer:eng->buf_q_norm offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                        } else {
                            [enc setComputePipelineState:eng->pso_rmsnorm_f32_bf16_3x_reg576];
                            [enc setBuffer:eng->buf_attn_in offset:0 atIndex:0];
                            [enc setBuffer:L.q_in_norm offset:0 atIndex:1]; [enc setBuffer:L.k_in_norm offset:0 atIndex:2]; [enc setBuffer:L.v_in_norm offset:0 atIndex:3];
                            [enc setBuffer:eng->buf_q_norm offset:0 atIndex:4]; [enc setBuffer:eng->buf_k_norm offset:0 atIndex:5]; [enc setBuffer:eng->buf_v_norm offset:0 atIndex:6];
                            [enc setBytes:&eps length:4 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                        }
                    } else {
                        DepthAttnParams dpm{1u, 4u, D, eng->max_chunk, 0, kDepthScale};
                        [enc setComputePipelineState:eng->pso_depth_attn_pf_q4k1];
                        [enc setBuffer:eng->buf_msg_bank_block offset:0 atIndex:0]; [enc setBuffer:eng->buf_msg_bank_part offset:0 atIndex:1];
                        [enc setBuffer:eng->w_msg_q[v_lid[vi] - 6] offset:0 atIndex:2]; [enc setBuffer:eng->buf_messages offset:0 atIndex:3];
                        [enc setBytes:&dpm length:sizeof(dpm) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                        [enc setComputePipelineState:eng->pso_msg_prep_3x_pf_576];
                        [enc setBuffer:eng->buf_attn_in offset:0 atIndex:0]; [enc setBuffer:eng->buf_messages offset:0 atIndex:1];
                        [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:2]; [enc setBytes:&Q length:4 atIndex:3];
                        [enc setBytes:&M length:4 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                    }
                }
                [enc setComputePipelineState:eng->pso_unweighted_f32_f32_reg576];
                [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:0]; [enc setBuffer:eng->buf_normed_res offset:0 atIndex:1];
                [enc setBytes:&eps length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                uint32_t nb2 = std::max(1u, v_nb[vi]);
                DepthAttnParams dp2{nb2, 1u, D, eng->max_chunk, 0, kDepthScale};
                [enc setComputePipelineState:eng->pso_depth_attn_pf_q1[nb2]];
                [enc setBuffer:eng->buf_block_states offset:0 atIndex:0]; [enc setBuffer:eng->buf_normed_res offset:0 atIndex:1];
                [enc setBuffer:L.mlp_res_q offset:0 atIndex:2]; [enc setBuffer:eng->buf_mlp_in offset:0 atIndex:3];
                [enc setBytes:&dp2 length:sizeof(dp2) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                if (!v_msg[vi]) {
                    [enc setComputePipelineState:eng->pso_rmsnorm_f32_bf16_reg576];
                    [enc setBuffer:eng->buf_mlp_in offset:0 atIndex:0]; [enc setBuffer:L.mlp_norm offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_msg_prep_1x_pf_576];
                    [enc setBuffer:eng->buf_mlp_in offset:0 atIndex:0]; [enc setBuffer:eng->buf_messages offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_msg_cat offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                }
            }
        });

        double t_msg24 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            size_t sk_c = 0;
            std::vector<InklingEngine::PendingSkReduce> psk;
            for (int vi = 0; vi < 48; ++vi) {
                if (!v_msg[vi]) continue;
                const LayerWeights& L = eng->layers[v_lid[vi]];
                eng->enc_msg_attn_3x_pf(enc, L, M, sk_c, psk);
                // MLP MessageGate (down_w + msg_apply_pf_h16 + rmsnorm_reg576)
                eng->enc_gemm_conc_stage1(enc, eng->buf_msg_cat, 0, L.ctrl[3].down_w, 0, eng->buf_msg_z, 0, nil, 0, M, kGateRank, 2u * kHidden, false, sk_c, psk);
                if (!psk.empty()) eng->enc_gemm_flush_sk(enc, psk, sk_c);
                else [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MsgApplyPfParams mp{M, D, 1u, 0u, 3u};
                [enc setComputePipelineState:eng->pso_msg_apply_pf_h16];
                [enc setBuffer:eng->buf_mlp_in offset:0 atIndex:0]; [enc setBuffer:eng->buf_messages offset:0 atIndex:1];
                [enc setBuffer:eng->buf_msg_z offset:0 atIndex:2]; [enc setBuffer:L.ctrl[3].forget_w offset:0 atIndex:3];
                [enc setBuffer:L.ctrl[3].gain_w offset:0 atIndex:4]; [enc setBuffer:eng->buf_msg_y offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:eng->pso_rmsnorm_f32_bf16_reg576];
                [enc setBuffer:eng->buf_msg_y offset:0 atIndex:0]; [enc setBuffer:L.mlp_norm offset:0 atIndex:1];
                [enc setBuffer:eng->buf_mlp_norm offset:0 atIndex:2]; [enc setBytes:&eps length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }, true);

        // 2. QKV projections (48 visits, concurrent burst as in enc_layer)
        double t_qkv48 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            size_t sk_cursor = 0;
            std::vector<InklingEngine::PendingSkReduce> psk;
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (M >= 64) {
                    eng->enc_qkv_scatter_pf(enc, L, v_msg[vi], M, sk_cursor, psk);
                } else if (!L.full) {
                    id<MTLBuffer> xb_k = v_msg[vi] ? eng->buf_k_norm : eng->buf_q_norm;
                    id<MTLBuffer> xb_v = v_msg[vi] ? eng->buf_v_norm : eng->buf_q_norm;
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 0    * kHidden * 2, eng->buf_q_raw, 0, nil, 0, M, 3072, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 3072 * kHidden * 2, eng->buf_r_raw, 0, nil, 0, M,  384, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 3456 * kHidden * 2, eng->buf_gate,  0, nil, 0, M, 3072, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 6528 * kHidden * 2, eng->buf_sinks, 0, nil, 0, M,   24, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, xb_k,            0, L.w_qkvrg_all, 6552 * kHidden * 2, eng->buf_k_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, xb_v,            0, L.w_qkvrg_all, 7576 * kHidden * 2, eng->buf_v_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, psk);
                } else {
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 0    * kHidden * 2, eng->buf_q_raw, 0, nil, 0, M, 3072, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 3072 * kHidden * 2, eng->buf_r_raw, 0, nil, 0, M,  384, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 3456 * kHidden * 2, eng->buf_gate,  0, nil, 0, M, 3072, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_q_norm, 0, L.w_qkvrg_all, 6528 * kHidden * 2, eng->buf_sinks, 0, nil, 0, M,   24, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_k_norm, 0, L.w_k_all,     0    * kHidden * 2, eng->buf_k_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_k_norm, 0, L.w_k_all,     1024 * kHidden * 2, eng->buf_k_dyn, 0, nil, 0, M,   32, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_v_norm, 0, L.w_v_all,     0    * kHidden * 2, eng->buf_v_raw, 0, nil, 0, M, 1024, kHidden, false, sk_cursor, psk);
                    eng->enc_gemm_conc_stage1(enc, eng->buf_v_norm, 0, L.w_v_all,     1024 * kHidden * 2, eng->buf_v_dyn, 0, nil, 0, M,   32, kHidden, false, sk_cursor, psk);
                }
                if (!psk.empty()) eng->enc_gemm_flush_sk(enc, psk, sk_cursor);
                else [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }, true);

        // 3. KV SConv + QRelPrep (48 visits concurrent)
        double t_kvqrel48 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                VisitCache& vc = eng->caches[vi];
                KvSconvParams kp{M, 0u, vc.kv_cap, L.full ? 0u : 1u, 1u, kQkClip, kRmsEps};
                KvSconvParams vp{M, 0u, vc.kv_cap, L.full ? 0u : 1u, 0u, kQkClip, kRmsEps};
                if (!L.full) {
                    [enc setComputePipelineState:eng->pso_kv_sconv_static_par];
                    [enc setBuffer:eng->buf_k_raw offset:0 atIndex:0]; [enc setBuffer:L.k_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.conv_k offset:0 atIndex:2]; [enc setBuffer:vc.k_cache offset:0 atIndex:3]; [enc setBytes:&kp length:sizeof(kp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setBuffer:eng->buf_v_raw offset:0 atIndex:0]; [enc setBuffer:L.v_sconv_w offset:0 atIndex:1];
                    [enc setBuffer:vc.conv_v offset:0 atIndex:2]; [enc setBuffer:vc.v_cache offset:0 atIndex:3]; [enc setBytes:&vp length:sizeof(vp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_kv_sconv_dynamic_par];
                    [enc setBuffer:eng->buf_k_raw offset:0 atIndex:0]; [enc setBuffer:L.k_sconv_w offset:0 atIndex:1]; [enc setBuffer:eng->buf_k_dyn offset:0 atIndex:2];
                    [enc setBuffer:vc.conv_k offset:0 atIndex:3]; [enc setBuffer:vc.k_cache offset:0 atIndex:4]; [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setBuffer:eng->buf_v_raw offset:0 atIndex:0]; [enc setBuffer:L.v_sconv_w offset:0 atIndex:1]; [enc setBuffer:eng->buf_v_dyn offset:0 atIndex:2];
                    [enc setBuffer:vc.conv_v offset:0 atIndex:3]; [enc setBuffer:vc.v_cache offset:0 atIndex:4]; [enc setBytes:&vp length:sizeof(vp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kNumKvHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                QRelParams qrp{M, 0u, L.full ? 1u : 0u, kQkClip, kRelClip, kLogFloor, kLogAlpha};
                [enc setComputePipelineState:eng->pso_q_rel_clip_pf];
                [enc setBuffer:eng->buf_q_raw offset:0 atIndex:0]; [enc setBuffer:eng->buf_r_raw offset:0 atIndex:1];
                [enc setBuffer:L.q_l2_scale offset:0 atIndex:2]; [enc setBuffer:L.rel_l2_scale offset:0 atIndex:3];
                [enc setBuffer:eng->buf_q_ready offset:0 atIndex:4]; [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:5];
                [enc setBytes:&qrp length:sizeof(qrp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t R_rel = M * kNumHeads;
                [enc setComputePipelineState:eng->pso_rel_proj_mma_pf];
                [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:0]; [enc setBuffer:L.rel_proj offset:0 atIndex:1];
                [enc setBuffer:eng->buf_rel_bias offset:0 atIndex:2]; [enc setBytes:&R_rel length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16u, (R_rel + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }, true);

        // 4. Attention: 40 SWA visits (@pos=1024 full window) + 8 Global visits (@pos=0 and @pos=sim_pos_32k)
        double t_attn_swa40 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                if (eng->layers[v_lid[vi]].full) continue;
                VisitCache& vc = eng->caches[vi];
                AttnParams ap{M, 1024u, vc.kv_cap, 1u, kSwaWindow, 1u, kAttnScale};
                [enc setComputePipelineState:eng->pso_attn_prefill_gqa3];
                [enc setBuffer:eng->buf_q_ready offset:0 atIndex:0]; [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                [enc setBuffer:vc.v_cache offset:0 atIndex:2]; [enc setBuffer:eng->buf_rel_bias offset:0 atIndex:3];
                [enc setBuffer:eng->buf_sinks offset:0 atIndex:4]; [enc setBuffer:eng->buf_gate offset:0 atIndex:5];
                [enc setBuffer:eng->buf_attn_out offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, kNumKvHeads, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            }
        });
        double t_attn_glob0 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                if (!eng->layers[v_lid[vi]].full) continue;
                VisitCache& vc = eng->caches[vi];
                AttnParams ap{M, 0u, vc.kv_cap, 0u, 0u, 1u, kAttnScale};
                [enc setComputePipelineState:eng->pso_attn_prefill_gqa3];
                [enc setBuffer:eng->buf_q_ready offset:0 atIndex:0]; [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                [enc setBuffer:vc.v_cache offset:0 atIndex:2]; [enc setBuffer:eng->buf_rel_bias offset:0 atIndex:3];
                [enc setBuffer:eng->buf_sinks offset:0 atIndex:4]; [enc setBuffer:eng->buf_gate offset:0 atIndex:5];
                [enc setBuffer:eng->buf_attn_out offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, kNumKvHeads, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            }
        });
        double t_attn_glob32k = 0.0;
        if (sim_pos_32k > 0) {
            uint32_t sp = uint32_t(sim_pos_32k);
            bool use_2p = (sp >= 2048u);
            size_t far_ml_off_p = size_t(M) * kNumHeads * kHeadDim * 4u;
            t_attn_glob32k = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
                for (int vi = 0; vi < 48; ++vi) {
                    if (!eng->layers[v_lid[vi]].full) continue;
                    VisitCache& vc = eng->caches[vi];
                    AttnParams ap{M, sp, vc.kv_cap, 0u, 0u, 1u, kAttnScale};
                    if (use_2p) {
                        [enc setComputePipelineState:eng->pso_attn_prefill_far_1h];
                        [enc setBuffer:eng->buf_q_ready offset:0 atIndex:0]; [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache offset:0 atIndex:2]; [enc setBuffer:eng->buf_sinks offset:0 atIndex:3];
                        [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:4]; [enc setBuffer:eng->buf_moe_partial offset:far_ml_off_p atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, kNumHeads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:eng->pso_attn_prefill_near_gqa3];
                        [enc setBuffer:eng->buf_q_ready offset:0 atIndex:0]; [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache offset:0 atIndex:2]; [enc setBuffer:eng->buf_rel_bias offset:0 atIndex:3];
                        [enc setBuffer:eng->buf_gate offset:0 atIndex:4]; [enc setBuffer:eng->buf_attn_out offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                        [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:7]; [enc setBuffer:eng->buf_moe_partial offset:far_ml_off_p atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, kNumKvHeads, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                    } else {
                        [enc setComputePipelineState:eng->pso_attn_prefill_gqa3];
                        [enc setBuffer:eng->buf_q_ready offset:0 atIndex:0]; [enc setBuffer:vc.k_cache offset:0 atIndex:1];
                        [enc setBuffer:vc.v_cache offset:0 atIndex:2]; [enc setBuffer:eng->buf_rel_bias offset:0 atIndex:3];
                        [enc setBuffer:eng->buf_sinks offset:0 atIndex:4]; [enc setBuffer:eng->buf_gate offset:0 atIndex:5];
                        [enc setBuffer:eng->buf_attn_out offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, kNumKvHeads, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                    }
                }
            }, false, 1);
        }

        // 5. O-proj + post_sconv (48 visits)
        double t_oproj48 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (M >= 256) {
                    GemmParams gp_o{M, kHidden, kQDim, 0u};
                    [enc setComputePipelineState:eng->pso_f16_gemm_o_pk_64x64];
                    [enc setBuffer:eng->buf_attn_out offset:0 atIndex:0]; [enc setBuffer:L.w_o_pf_f16 offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_o_out offset:0 atIndex:2]; [enc setBytes:&gp_o length:sizeof(gp_o) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (M >= 64) {
                    GemmParams gp_o{M, kHidden, kQDim, 0u};
                    [enc setComputePipelineState:eng->pso_f16_gemm_o_pk_32x64];
                    [enc setBuffer:eng->buf_attn_out offset:0 atIndex:0]; [enc setBuffer:L.w_o_pf_f16 offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_o_out offset:0 atIndex:2]; [enc setBytes:&gp_o length:sizeof(gp_o) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    eng->enc_gemm(enc, eng->buf_attn_out, 0, L.w_o, 0, eng->buf_o_out, 0, nil, 0, M, kHidden, kQDim, false);
                }
            }
        });
        double t_postsconv96 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                VisitCache& vc = eng->caches[vi];
                PostSconvParams psp{M, kHidden, 1u, 0u, 0u};
                [enc setComputePipelineState:eng->pso_post_sconv_par];
                [enc setBuffer:eng->buf_o_out offset:0 atIndex:0]; [enc setBuffer:L.attn_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.conv_attn offset:0 atIndex:2]; [enc setBuffer:eng->buf_h offset:0 atIndex:3];
                [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:4]; [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:5];
                [enc setBuffer:eng->buf_h offset:0 atIndex:6]; [enc setBytes:&psp length:sizeof(psp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        });

        // 6. Router + Sort (48 visits)
        double t_router_sort48 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            float rscale = kRouteScale;
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                eng->enc_gemm(enc, eng->buf_mlp_norm, 0, L.router_w, 0, nil, 0, eng->buf_router_logits, 0, M, kNumExperts, kHidden, true);
                [enc setComputePipelineState:eng->pso_moe_router_select];
                [enc setBuffer:eng->buf_router_logits offset:0 atIndex:0]; [enc setBuffer:L.router_bias offset:0 atIndex:1];
                [enc setBuffer:eng->buf_top_idx offset:0 atIndex:2]; [enc setBuffer:eng->buf_top_w offset:0 atIndex:3];
                [enc setBytes:&rscale length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_sort_tiles];
                [enc setBuffer:eng->buf_top_idx offset:0 atIndex:0]; [enc setBuffer:eng->buf_pf_sorted_slots offset:0 atIndex:1];
                [enc setBuffer:eng->buf_pf_tile_desc offset:0 atIndex:2]; [enc setBuffer:eng->buf_pf_ind_args offset:0 atIndex:3];
                [enc setBytes:&M length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        // Print actual tile distribution from last real visit!
        const uint32_t* ind = static_cast<const uint32_t*>(eng->buf_pf_ind_args.contents);
        uint32_t nt64 = ind[1], nt32 = ind[5], nt16 = ind[9], nt8 = ind[13];

        // 7. MoE Zero-VRAM trim3 NVFP4 w13 (44 visits) & w2 (44 visits) & MXFP8 (4 visits) & reduce (48 visits)
        double t_w13_nv44 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (L.mxfp8) continue;
                [enc setComputePipelineState:eng->pso_moe_pf_w13_nvfp4_bm64];
                [enc setBuffer:eng->buf_mlp_norm_f16 offset:0 atIndex:0]; [enc setBuffer:eng->buf_pf_sorted_slots offset:0 atIndex:1];
                [enc setBuffer:eng->buf_pf_tile_desc offset:0 atIndex:2]; [enc setBuffer:L.w13_q offset:0 atIndex:3];
                [enc setBuffer:L.w13_s offset:0 atIndex:4]; [enc setBuffer:L.w13_gs offset:0 atIndex:5];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:6];
                [enc setBuffer:eng->buf_lut_nvfp4_c13 offset:0 atIndex:7];
                [enc setBuffer:eng->buf_lut_e4m3_f32 offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w13_nvfp4];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w13_nvfp4_bm16];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w13_nvfp4_bm8];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }, true);

        double t_w2_nv44 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (L.mxfp8) continue;
                [enc setComputePipelineState:eng->pso_moe_pf_w2_nvfp4_bm64];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:0]; [enc setBuffer:eng->buf_pf_sorted_slots offset:0 atIndex:1];
                [enc setBuffer:eng->buf_top_w offset:0 atIndex:2]; [enc setBuffer:eng->buf_pf_tile_desc offset:0 atIndex:3];
                [enc setBuffer:L.w2_q offset:0 atIndex:4]; [enc setBuffer:L.w2_s offset:0 atIndex:5];
                [enc setBuffer:L.w2_gs offset:0 atIndex:6]; [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:7];
                [enc setBuffer:eng->buf_lut_nvfp4_c13 offset:0 atIndex:8];
                [enc setBuffer:eng->buf_lut_e4m3_f32 offset:0 atIndex:9];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w2_nvfp4];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w2_nvfp4_bm16];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w2_nvfp4_bm8];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }, true);

        double t_mx4 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                if (!L.mxfp8) continue;
                [enc setComputePipelineState:eng->pso_moe_pf_w13_mxfp8_bm64];
                [enc setBuffer:eng->buf_mlp_norm_f16 offset:0 atIndex:0]; [enc setBuffer:eng->buf_pf_sorted_slots offset:0 atIndex:1];
                [enc setBuffer:eng->buf_pf_tile_desc offset:0 atIndex:2]; [enc setBuffer:L.w13_q offset:0 atIndex:3];
                [enc setBuffer:L.w13_s offset:0 atIndex:4]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:5];
                [enc setBuffer:eng->buf_lut_ue8m0_p8_h offset:0 atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w13_mxfp8];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w13_mxfp8_bm16];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w13_mxfp8_bm8];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:eng->pso_moe_pf_w2_mxfp8_bm64];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:0]; [enc setBuffer:eng->buf_pf_sorted_slots offset:0 atIndex:1];
                [enc setBuffer:eng->buf_top_w offset:0 atIndex:2]; [enc setBuffer:eng->buf_pf_tile_desc offset:0 atIndex:3];
                [enc setBuffer:L.w2_q offset:0 atIndex:4]; [enc setBuffer:L.w2_s offset:0 atIndex:5];
                [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:6]; [enc setBuffer:eng->buf_lut_ue8m0_p8_h offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w2_mxfp8];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w2_mxfp8_bm16];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->pso_moe_pf_w2_mxfp8_bm8];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->buf_pf_ind_args indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }, true);

        double t_moe_red48 = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            for (int vi = 0; vi < 48; ++vi) {
                const LayerWeights& L = eng->layers[v_lid[vi]];
                VisitCache& vc = eng->caches[vi];
                [enc setComputePipelineState:eng->pso_post_sconv_moe_reduce_par];
                [enc setBuffer:eng->buf_moe_partial offset:0 atIndex:0];
                [enc setBuffer:L.mlp_sconv_w offset:0 atIndex:1];
                [enc setBuffer:vc.conv_mlp offset:0 atIndex:2];
                [enc setBuffer:eng->buf_res_f32 offset:0 atIndex:3];
                [enc setBuffer:eng->buf_h offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_out offset:0 atIndex:5];
                [enc setBytes:&M length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(kHidden / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        });

        double t_df2_ctx = time_cb([&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> enc) {
            eng->enc_draft_update_ctx_kv(enc, M, false);
        });

        double sum0 = t_entry_nomsg + t_msg24 + t_qkv48 + t_kvqrel48 + t_attn_swa40 + t_attn_glob0
                    + t_oproj48 + t_postsconv96 + t_router_sort48 + t_w13_nv44 + t_w2_nv44 + t_mx4 + t_moe_red48 + t_df2_ctx;

        fprintf(stderr,
            "\n[PF_PROF M=%u tiles=(64:%u 32:%u 16:%u 8:%u)] wall=%.1fms (%.1f tok/s) | gpu_sum0=%.1fms\n"
            "  entry_depth=%.1f  msg24=%.1f  qkv48=%.1f  kvqrel48=%.1f\n"
            "  attn_swa40=%.1f  attn_glob8(@0K)=%.1f  attn_glob8(@32K)=%.1f\n"
            "  o_proj48=%.1f  postsconv96=%.1f  rtr_sort48=%.1f\n"
            "  w13_nv44=%.1f  w2_nv44=%.1f  mx4=%.1f  moe_red48=%.1f  df2_ctx=%.1f\n",
            M, nt64, nt32, nt16, nt8, wall_ms, (M * 1000.0 / wall_ms), sum0,
            t_entry_nomsg, t_msg24, t_qkv48, t_kvqrel48,
            t_attn_swa40, t_attn_glob0, t_attn_glob32k,
            t_oproj48, t_postsconv96, t_router_sort48,
            t_w13_nv44, t_w2_nv44, t_mx4, t_moe_red48, t_df2_ctx);
    }
}


} // extern "C"
