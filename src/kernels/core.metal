#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct bf8 {
    bfloat4 lo;
    bfloat4 hi;
};

// ============================================================================
// Constants & Exact Format Conversions (BF16, NVFP4 E2M1, FP8 E4M3FN, UE8M0)
// ============================================================================

inline float bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline ushort f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint rounding = 0x7FFFu + ((u >> 16) & 1u);
    return ushort((u + rounding) >> 16);
}

constant float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact IEEE-style FP8 E4M3FN decode (bias=7, no inf, 0x7F/0xFF=NaN -> 0)
inline float e4m3fn_to_f32(uchar b) {
    uint sign = (uint(b) & 0x80u) << 24;
    uint exp  = (uint(b) >> 3) & 0xFu;
    uint mant = uint(b) & 0x7u;
    float val;
    if (exp == 0u) {
        val = float(mant) * 0.001953125f; // mant * 2^-9
    } else {
        // (1 + mant/8) * 2^(exp - 7) = ldexp(8 + mant, exp - 10)
        uint bits = ((exp + 120u) << 23) | (mant << 20);
        val = as_type<float>(bits);
    }
    return as_type<float>(as_type<uint>(val) | sign);
}

inline float ue8m0_to_f32(uchar s) {
    return (s == 0u) ? 5.87747175e-39f : as_type<float>(uint(s) << 23);
}

inline float fast_sigmoid(float x) {
    float y = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

// ============================================================================
// 1. Embedding + RMSNorm (tokens[M] -> out[M, D] BF16)
// ============================================================================

kernel void embed_rmsnorm(
    device const int*    tokens   [[buffer(0)]],
    device const ushort* embed_w  [[buffer(1)]],
    device const ushort* norm_w   [[buffer(2)]],
    device ushort*       out      [[buffer(3)]],
    constant uint&       D        [[buffer(4)]],
    constant float&      eps      [[buffer(5)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    int tok = tokens[m];
    device const ushort4* src4 = (device const ushort4*)(embed_w + size_t(tok) * D);
    device const ushort4* w4   = (device const ushort4*)norm_w;
    uint d4 = D >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = src4[i];
        float v0 = bf16_to_f32(xb.x), v1 = bf16_to_f32(xb.y), v2 = bf16_to_f32(xb.z), v3 = bf16_to_f32(xb.w);
        ss = metal::fma(v0, v0, ss);
        ss = metal::fma(v1, v1, ss);
        ss = metal::fma(v2, v2, ss);
        ss = metal::fma(v3, v3, ss);
    }
    ss = simd_sum(ss);
    threadgroup float buf[32];
    if (lane == 0) buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < (tg_sz >> 5)) ? buf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) buf[0] = metal::precise::rsqrt(metal::precise::divide(t, float(D)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = buf[0];
    device ushort4* dst4 = (device ushort4*)(out + size_t(m) * D);
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = src4[i];
        ushort4 wb = w4[i];
        float4 v = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w)) * inv;
        dst4[i] = ushort4(
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.x)) * bf16_to_f32(wb.x)),
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.y)) * bf16_to_f32(wb.y)),
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.z)) * bf16_to_f32(wb.z)),
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.w)) * bf16_to_f32(wb.w))
        );
    }
}

// ============================================================================
// 2. RMSNorm variants (unweighted BF16->F32, weighted F32->BF16, weighted BF16->BF16)
// ============================================================================

kernel void unweighted_rmsnorm_bf16_to_f32(
    device const ushort* x   [[buffer(0)]],
    device float*        out [[buffer(1)]],
    constant uint&       D   [[buffer(2)]],
    constant float&      eps [[buffer(3)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    device const ushort4* src4 = (device const ushort4*)(x + size_t(m) * D);
    uint d4 = D >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = src4[i];
        float v0 = bf16_to_f32(xb.x), v1 = bf16_to_f32(xb.y), v2 = bf16_to_f32(xb.z), v3 = bf16_to_f32(xb.w);
        ss = metal::fma(v0, v0, ss);
        ss = metal::fma(v1, v1, ss);
        ss = metal::fma(v2, v2, ss);
        ss = metal::fma(v3, v3, ss);
    }
    ss = simd_sum(ss);
    threadgroup float buf[32];
    if (lane == 0) buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < (tg_sz >> 5)) ? buf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) buf[0] = metal::precise::rsqrt(metal::precise::divide(t, float(D)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = buf[0];
    device float4* dst4 = (device float4*)(out + size_t(m) * D);
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = src4[i];
        float4 v = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w));
        dst4[i] = v * inv;
    }
}

kernel void unweighted_rmsnorm_f32_to_f32(
    device const float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant uint&      D   [[buffer(2)]],
    constant float&     eps [[buffer(3)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    device const float4* src4 = (device const float4*)(x + size_t(m) * D);
    uint d4 = D >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 v = src4[i];
        ss = metal::fma(v.x, v.x, ss);
        ss = metal::fma(v.y, v.y, ss);
        ss = metal::fma(v.z, v.z, ss);
        ss = metal::fma(v.w, v.w, ss);
    }
    ss = simd_sum(ss);
    threadgroup float buf[32];
    if (lane == 0) buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < (tg_sz >> 5)) ? buf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) buf[0] = metal::precise::rsqrt(metal::precise::divide(t, float(D)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = buf[0];
    device float4* dst4 = (device float4*)(out + size_t(m) * D);
    for (uint i = tid; i < d4; i += tg_sz) {
        dst4[i] = src4[i] * inv;
    }
}

kernel void rmsnorm_f32_to_bf16(
    device const float*  x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device ushort*       out [[buffer(2)]],
    constant uint&       D   [[buffer(3)]],
    constant float&      eps [[buffer(4)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    device const float4* src4 = (device const float4*)(x + size_t(m) * D);
    device const ushort4* w4  = (device const ushort4*)w;
    uint d4 = D >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 v = src4[i];
        ss = metal::fma(v.x, v.x, ss);
        ss = metal::fma(v.y, v.y, ss);
        ss = metal::fma(v.z, v.z, ss);
        ss = metal::fma(v.w, v.w, ss);
    }
    ss = simd_sum(ss);
    threadgroup float buf[32];
    if (lane == 0) buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < (tg_sz >> 5)) ? buf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) buf[0] = metal::precise::rsqrt(metal::precise::divide(t, float(D)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = buf[0];
    device ushort4* dst4 = (device ushort4*)(out + size_t(m) * D);
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 v = src4[i] * inv;
        ushort4 wb = w4[i];
        dst4[i] = ushort4(
            f32_to_bf16(v.x * bf16_to_f32(wb.x)),
            f32_to_bf16(v.y * bf16_to_f32(wb.y)),
            f32_to_bf16(v.z * bf16_to_f32(wb.z)),
            f32_to_bf16(v.w * bf16_to_f32(wb.w))
        );
    }
}

kernel void rmsnorm_bf16_to_bf16(
    device const ushort* x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device ushort*       out [[buffer(2)]],
    constant uint&       D   [[buffer(3)]],
    constant float&      eps [[buffer(4)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    device const ushort4* src4 = (device const ushort4*)(x + size_t(m) * D);
    device const ushort4* w4   = (device const ushort4*)w;
    uint d4 = D >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = src4[i];
        float v0 = bf16_to_f32(xb.x), v1 = bf16_to_f32(xb.y), v2 = bf16_to_f32(xb.z), v3 = bf16_to_f32(xb.w);
        ss = metal::fma(v0, v0, ss);
        ss = metal::fma(v1, v1, ss);
        ss = metal::fma(v2, v2, ss);
        ss = metal::fma(v3, v3, ss);
    }
    ss = simd_sum(ss);
    threadgroup float buf[32];
    if (lane == 0) buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < (tg_sz >> 5)) ? buf[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) buf[0] = metal::precise::rsqrt(metal::precise::divide(t, float(D)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = buf[0];
    device ushort4* dst4 = (device ushort4*)(out + size_t(m) * D);
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = src4[i];
        ushort4 wb = w4[i];
        float4 v = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w)) * inv;
        dst4[i] = ushort4(
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.x)) * bf16_to_f32(wb.x)),
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.y)) * bf16_to_f32(wb.y)),
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.z)) * bf16_to_f32(wb.z)),
            f32_to_bf16(bf16_to_f32(f32_to_bf16(v.w)) * bf16_to_f32(wb.w))
        );
    }
}

// ============================================================================
// 3. Depth Attention (BlockAttentionResidual & MessageInput)
// blocks: [K, block_stride_rows, D] FP32 (starting at block_offset)
// partial: [M, D] FP32
// queries: [Q, D] FP32
// out: [M, Q, D] FP32
// Supports K in [1..4], Q in [1..4]
// ============================================================================

struct DepthAttnParams {
    uint K;
    uint Q;
    uint D;
    uint block_stride_rows; // max_M allocated per block slot
    uint block_start_idx;   // 0 normally, 2 for message bank
    float scale;            // 1.0 / sqrt(2304) = 1/48
};

kernel void depth_attention_kernel(
    device const float* blocks  [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant DepthAttnParams& p [[buffer(4)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint K = p.K;
    uint N = K + 1; // max 5
    uint Q = p.Q;   // max 4
    uint D = p.D;

    float acc[20]; // N <= 5, Q <= 4 -> 20
    for (uint i = 0; i < N * Q; ++i) acc[i] = 0.0f;

    for (uint d = tid; d < D; d += tg_sz) {
        float x[5];
        for (uint i = 0; i < K; ++i) {
            uint bidx = p.block_start_idx + i;
            x[i] = blocks[(size_t(bidx) * p.block_stride_rows + m) * D + d];
        }
        x[K] = partial[size_t(m) * D + d];
        for (uint j = 0; j < Q; ++j) {
            float qv = queries[j * D + d];
            for (uint i = 0; i < N; ++i) {
                acc[i * Q + j] += x[i] * qv;
            }
        }
    }

    threadgroup float buf[20][16]; // tg_sz <= 512 -> up to 16 simdgroups (288 = 9 simdgroups exact for D=2304!)
    for (uint i = 0; i < N * Q; ++i) {
        float v = simd_sum(acc[i]);
        if (lane == 0) buf[i][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[20];
    uint nsg = tg_sz / 32;
    for (uint i = 0; i < N * Q; ++i) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += buf[i][s];
        w[i] = t * p.scale;
    }
    for (uint j = 0; j < Q; ++j) {
        float mx = -INFINITY;
        for (uint i = 0; i < N; ++i) mx = max(mx, w[i * Q + j]);
        float z = 0.0f;
        for (uint i = 0; i < N; ++i) {
            w[i * Q + j] = metal::exp(w[i * Q + j] - mx);
            z += w[i * Q + j];
        }
        for (uint i = 0; i < N; ++i) w[i * Q + j] = metal::precise::divide(w[i * Q + j], z);
    }

    for (uint d = tid; d < D; d += tg_sz) {
        float x[5];
        for (uint i = 0; i < K; ++i) {
            uint bidx = p.block_start_idx + i;
            x[i] = blocks[(size_t(bidx) * p.block_stride_rows + m) * D + d];
        }
        x[K] = partial[size_t(m) * D + d];
        for (uint j = 0; j < Q; ++j) {
            float o = 0.0f;
            for (uint i = 0; i < N; ++i) o += w[i * Q + j] * x[i];
            out[(size_t(m) * Q + j) * D + d] = o;
        }
    }
}

// ============================================================================
// 4. MessageGate (Loop Passes 1 & 2)
// Step A: concat(unweighted_rms(x), unweighted_rms(msg)) -> cat_bf16[M, 2*D]
// Step B: z[M, 64] = cat_bf16 @ down_w.T (uses standard bf16_gemv/gemm)
// Step C: fused_msg_gate_norm: fg=tanh(z@forget_w.T), mg=tanh(z@gain_w.T),
//         y = (1-fg)*x + mg*msg -> RMSNorm(y, ln_w) -> out_bf16[M, D]
// ============================================================================

kernel void msg_gate_prep_cat(
    device const float* x_in  [[buffer(0)]], // stride x_stride_q * D (when Q>1), offset x_q_idx * D
    device const float* msg   [[buffer(1)]], // [M, 4, D], offset msg_idx * D
    device ushort*      cat   [[buffer(2)]], // [M, 2*D]
    constant uint&      D     [[buffer(3)]],
    constant uint&      x_stride_vecs [[buffer(4)]], // 1 or 3
    constant uint&      x_vec_idx     [[buffer(5)]],
    constant uint&      msg_vec_idx   [[buffer(6)]],
    constant float&     eps   [[buffer(7)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    device const float4* xp4 = (device const float4*)(x_in + (size_t(m) * x_stride_vecs + x_vec_idx) * D);
    device const float4* mp4 = (device const float4*)(msg + (size_t(m) * 4 + msg_vec_idx) * D);
    uint d4 = D >> 2;
    float ssx = 0.0f, ssm = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 vx = xp4[i], vm = mp4[i];
        ssx = metal::fma(vx.x, vx.x, ssx);
        ssx = metal::fma(vx.y, vx.y, ssx);
        ssx = metal::fma(vx.z, vx.z, ssx);
        ssx = metal::fma(vx.w, vx.w, ssx);
        ssm = metal::fma(vm.x, vm.x, ssm);
        ssm = metal::fma(vm.y, vm.y, ssm);
        ssm = metal::fma(vm.z, vm.z, ssm);
        ssm = metal::fma(vm.w, vm.w, ssm);
    }
    ssx = simd_sum(ssx);
    ssm = simd_sum(ssm);
    threadgroup float bufx[32], bufm[32];
    if (lane == 0) { bufx[sg] = ssx; bufm[sg] = ssm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tx = (lane < (tg_sz >> 5)) ? bufx[lane] : 0.0f;
        float tm = (lane < (tg_sz >> 5)) ? bufm[lane] : 0.0f;
        tx = simd_sum(tx); tm = simd_sum(tm);
        if (lane == 0) {
            bufx[0] = metal::precise::rsqrt(metal::precise::divide(tx, float(D)) + eps);
            bufm[0] = metal::precise::rsqrt(metal::precise::divide(tm, float(D)) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invx = bufx[0], invm = bufm[0];
    device ushort4* dstx4 = (device ushort4*)(cat + size_t(m) * (2 * D));
    device ushort4* dstm4 = (device ushort4*)(cat + size_t(m) * (2 * D) + D);
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 vx = xp4[i] * invx, vm = mp4[i] * invm;
        dstx4[i] = ushort4(f32_to_bf16(vx.x), f32_to_bf16(vx.y), f32_to_bf16(vx.z), f32_to_bf16(vx.w));
        dstm4[i] = ushort4(f32_to_bf16(vm.x), f32_to_bf16(vm.y), f32_to_bf16(vm.z), f32_to_bf16(vm.w));
    }
}

// Parallelized MessageGate Apply (BF16 weights -> FP32 output y[M, D], zero single-TG bottleneck!)
// Grid: (D / 8 = 288, M, 1), TG: 128 threads (4 simdgroups x 2 dims/sg; 16 lanes/dim x 4 elems = 64 rank!)
kernel void msg_gate_apply_bf16_fast(
    device const float*  x_in     [[buffer(0)]],
    device const float*  msg      [[buffer(1)]],
    device const ushort* z_in     [[buffer(2)]], // [M, 64] BF16 (matches mlx-lm down_proj BF16 output!)
    device const ushort* forget_w [[buffer(3)]], // [D, 64] BF16
    device const ushort* gain_w   [[buffer(4)]], // [D, 64] BF16
    device float*        y_out    [[buffer(5)]], // [M, D] FP32
    constant uint&       D        [[buffer(6)]],
    constant uint&       x_stride_vecs [[buffer(7)]],
    constant uint&       x_vec_idx     [[buffer(8)]],
    constant uint&       msg_vec_idx   [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = d_grp (0..287), y = m
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint m = tgid.y;
    threadgroup float zs[64];
    if (tid < 64) {
        zs[tid] = bf16_to_f32(z_in[size_t(m) * 64 + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub   = lane >> 4;     // 0 or 1 (2 dims per simdgroup)
    uint slane = lane & 15u;    // 0..15 (16 lanes x 4 elems = 64)
    uint d     = (tgid.x * 4 + sg) * 2 + sub;
    if (d >= D) return;

    float4 zv = *(threadgroup const float4*)(zs + slane * 4);
    ushort4 fb = ((device const ushort4*)(forget_w + size_t(d) * 64))[slane];
    ushort4 gb = ((device const ushort4*)(gain_w   + size_t(d) * 64))[slane];
    float4 fv = float4(bf16_to_f32(fb.x), bf16_to_f32(fb.y), bf16_to_f32(fb.z), bf16_to_f32(fb.w));
    float4 gv = float4(bf16_to_f32(gb.x), bf16_to_f32(gb.y), bf16_to_f32(gb.z), bf16_to_f32(gb.w));

    float df = dot(zv, fv);
    float dg = dot(zv, gv);
    df += simd_shuffle_xor(df, 8); df += simd_shuffle_xor(df, 4);
    df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 1);
    dg += simd_shuffle_xor(dg, 8); dg += simd_shuffle_xor(dg, 4);
    dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 1);

    if (slane == 0) {
        float xv = x_in[(size_t(m) * x_stride_vecs + x_vec_idx) * D + d];
        float mv = msg[(size_t(m) * 4 + msg_vec_idx) * D + d];
        float fg = metal::precise::tanh(df);
        float mg = metal::precise::tanh(dg);
        y_out[size_t(m) * D + d] = (1.0f - fg) * xv + mg * mv;
    }
}

kernel void copy_u32_kernel(
    device const uint* src [[buffer(0)]],
    device uint*       dst [[buffer(1)]],
    constant uint&     N   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) dst[gid] = src[gid];
}

kernel void msg_gate_apply_rmsnorm(
    device const float*  x_in     [[buffer(0)]],
    device const float*  msg      [[buffer(1)]],
    device const float*  z_in     [[buffer(2)]], // [M, 64] FP32
    device const float*  forget_w [[buffer(3)]], // [D, 64] FP32
    device const float*  gain_w   [[buffer(4)]], // [D, 64] FP32
    device const ushort* ln_w     [[buffer(5)]], // [D] BF16
    device ushort*       out      [[buffer(6)]], // [M, D] BF16
    constant uint&       D        [[buffer(7)]],
    constant uint&       x_stride_vecs [[buffer(8)]],
    constant uint&       x_vec_idx     [[buffer(9)]],
    constant uint&       msg_vec_idx   [[buffer(10)]],
    constant float&      eps      [[buffer(11)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float zs[64];
    if (tid < 64) {
        zs[tid] = z_in[size_t(m) * 64 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* xp = x_in + (size_t(m) * x_stride_vecs + x_vec_idx) * D;
    device const float* mp = msg  + (size_t(m) * 4 + msg_vec_idx) * D;

    // 2304 / 256 = 9 elements per thread! Store in registers to avoid second pass matmul.
    float y_reg[10];
    float ss = 0.0f;
    uint idx = 0;
    for (uint d = tid; d < D; d += tg_sz) {
        device const float* fw = forget_w + size_t(d) * 64;
        device const float* gw = gain_w   + size_t(d) * 64;
        float df = 0.0f, dg = 0.0f;
        for (uint r = 0; r < 64; r += 4) {
            float4 zv = *(threadgroup const float4*)(zs + r);
            float4 fv = *(device const float4*)(fw + r);
            float4 gv = *(device const float4*)(gw + r);
            df += dot(zv, fv);
            dg += dot(zv, gv);
        }
        float fg = metal::precise::tanh(df);
        float mg = metal::precise::tanh(dg);
        float y = (1.0f - fg) * xp[d] + mg * mp[d];
        y_reg[idx++] = y;
        ss += y * y;
    }
    ss = simd_sum(ss);
    threadgroup float buf[8];
    if (lane == 0) buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < tg_sz / 32; ++s) t += buf[s];
        buf[0] = 1.0f / metal::precise::sqrt(t / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = buf[0];
    device ushort* dst = out + size_t(m) * D;
    idx = 0;
    for (uint d = tid; d < D; d += tg_sz) {
        dst[d] = f32_to_bf16(y_reg[idx++] * inv * bf16_to_f32(ln_w[d]));
    }
}

// ============================================================================
// 5. BF16 Dense Linear: GEMV (M=1), Small-M GEMM (1<=M<=8), and Tiled GEMM (M>8)
// W: [N, K] BF16, X: [M, K] BF16 -> Y: [M, N] BF16 (or F32)
// ============================================================================

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint out_is_f32;
};

// Ultra-fast M=1 BF16 GEMV: 4 simdgroups/TG, 2 rows per simdgroup = 8 rows/TG
// Vectorized ushort4 (8-byte) loads along K; 32 lanes * 4 = 128 elems per iter!
kernel void bf16_gemv_m1(
    device const ushort* X [[buffer(0)]],
    device const ushort* W [[buffer(1)]],
    device ushort*       Y_bf16 [[buffer(2)]],
    device float*        Y_f32  [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = (tg_id * 4 + sg) * 2;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1 < p.N);

    device const bf8* w0 = (device const bf8*)(W + size_t(row0) * p.K);
    device const bf8* w1 = has_r1 ? (device const bf8*)(W + size_t(row0 + 1) * p.K) : w0;
    device const bf8* xv = (device const bf8*)X;

    uint k8 = p.K >> 3;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint i = lane; i < k8; i += 32) {
        bf8 xb = xv[i];
        float4 xlo = float4(xb.lo);
        float4 xhi = float4(xb.hi);

        bf8 wb0 = w0[i];
        acc0 += dot(xlo, float4(wb0.lo)) + dot(xhi, float4(wb0.hi));

        if (has_r1) {
            bf8 wb1 = w1[i];
            acc1 += dot(xlo, float4(wb1.lo)) + dot(xhi, float4(wb1.hi));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        if (p.out_is_f32) {
            Y_f32[row0] = acc0;
            if (has_r1) Y_f32[row0 + 1] = acc1;
        } else {
            Y_bf16[row0] = f32_to_bf16(acc0);
            if (has_r1) Y_bf16[row0 + 1] = f32_to_bf16(acc1);
        }
    }
}

// Small-M BF16 GEMM (1 <= M <= 8, e.g., MTP verify batch):
// Reads W ONCE from DRAM for all M tokens! 4 simdgroups/TG, 1 row per simdgroup -> 4 rows/TG.
kernel void bf16_gemm_small_m(
    device const ushort* X [[buffer(0)]],
    device const ushort* W [[buffer(1)]],
    device ushort*       Y_bf16 [[buffer(2)]],
    device float*        Y_f32  [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id * 4 + sg;
    if (row >= p.N) return;

    device const ushort4* wv = (device const ushort4*)(W + size_t(row) * p.K);
    uint k4 = p.K / 4;
    uint M = p.M;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint i = lane; i < k4; i += 32) {
        ushort4 wb = wv[i];
        float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        for (uint m = 0; m < M; ++m) {
            ushort4 xb = ((device const ushort4*)(X + size_t(m) * p.K))[i];
            float4 xf = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w));
            acc[m] += dot(xf, wf);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) {
            if (p.out_is_f32) {
                Y_f32[size_t(m) * p.N + row] = s;
            } else {
                Y_bf16[size_t(m) * p.N + row] = f32_to_bf16(s);
            }
        }
    }
}

// High-throughput Tiled Prefill BF16 GEMM using exact FP32 simdgroup_float8x8!
// Tile: BM = 32, BN = 32, BK = 16; 4 simdgroups (2x2 layout, each computes 16x16 = 2x2 frags of 8x8)
kernel void bf16_gemm_tiled(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat*       Y_bf16 [[buffer(2)]],
    device float*        Y_f32  [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 16;
    constexpr uint LDA = BK + 4; // 20 floats
    constexpr uint LDB = BN + 4; // 36 floats
    constexpr uint LDC = BN + 4; // 36 floats

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup float As[BM * LDA];
    threadgroup float Bs[BK * LDB];
    threadgroup float Cs[BM * LDC];

    simdgroup_float8x8 C[2][2];
    simdgroup_float8x8 C_half[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg >> 1) * 16;
    uint sg_n = (sg & 1) * 16;
    bool use_sk2 = (p.M <= 64 && p.N <= 2304 && (p.K % 32 == 0));
    uint k_half = use_sk2 ? (p.K / 2) : p.K;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        if (use_sk2 && k0 == k_half) {
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) {
                    C_half[i][j] = C[i][j];
                    C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
        }
        {
            uint r = tid >> 2;
            uint c4 = (tid & 3) * 4;
            uint gm = m0 + r;
            uint gk = k0 + c4;
            if (gm < p.M && gk + 3 < p.K) {
                bfloat4 xv = *(device const bfloat4*)(X + size_t(gm) * p.K + gk);
                As[r * LDA + c4 + 0] = float(xv[0]);
                As[r * LDA + c4 + 1] = float(xv[1]);
                As[r * LDA + c4 + 2] = float(xv[2]);
                As[r * LDA + c4 + 3] = float(xv[3]);
            } else {
                for (uint j = 0; j < 4; ++j) {
                    As[r * LDA + c4 + j] = (gm < p.M && gk + j < p.K) ? float(X[size_t(gm) * p.K + gk + j]) : 0.0f;
                }
            }
        }
        {
            uint n = tid >> 2;
            uint k4 = (tid & 3) * 4;
            uint gn = n0 + n;
            uint gk = k0 + k4;
            bfloat4 wv = bfloat4(bfloat(0.0f));
            if (gn < p.N && gk + 3 < p.K) {
                wv = *(device const bfloat4*)(W + size_t(gn) * p.K + gk);
            } else if (gn < p.N) {
                for (uint j = 0; j < 4; ++j) {
                    if (gk + j < p.K) wv[j] = W[size_t(gn) * p.K + gk + j];
                }
            }
            Bs[(k4 + 0) * LDB + n] = float(wv[0]);
            Bs[(k4 + 1) * LDB + n] = float(wv[1]);
            Bs[(k4 + 2) * LDB + n] = float(wv[2]);
            Bs[(k4 + 3) * LDB + n] = float(wv[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0; kb < BK; kb += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0) * LDA + kb, LDA);
            simdgroup_load(a1, As + (sg_m + 8) * LDA + kb, LDA);
            simdgroup_load(b0, Bs + kb * LDB + (sg_n + 0), LDB);
            simdgroup_load(b1, Bs + kb * LDB + (sg_n + 8), LDB);
            simdgroup_multiply_accumulate(C[0][0], a0, b0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], a0, b1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], a1, b0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], a1, b1, C[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (use_sk2) {
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                C[i][j].thread_elements()[0] += C_half[i][j].thread_elements()[0];
                C[i][j].thread_elements()[1] += C_half[i][j].thread_elements()[1];
            }
    }

    simdgroup_store(C[0][0], Cs + (sg_m + 0) * LDC + (sg_n + 0), LDC);
    simdgroup_store(C[0][1], Cs + (sg_m + 0) * LDC + (sg_n + 8), LDC);
    simdgroup_store(C[1][0], Cs + (sg_m + 8) * LDC + (sg_n + 0), LDC);
    simdgroup_store(C[1][1], Cs + (sg_m + 8) * LDC + (sg_n + 8), LDC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float v = Cs[r * LDC + c];
            if (p.out_is_f32) {
                Y_f32[size_t(gm) * p.N + gn] = v;
            } else {
                Y_bf16[size_t(gm) * p.N + gn] = bfloat(v);
            }
        }
    }
}

// ============================================================================
// 6. Causal Short Convolutions + KV Norm/Clip + Direct KV Cache Append
// ============================================================================

// Static SConv (groups=C, K=4) + optional L2 clip (K) or unweighted RMSNorm (V) -> write KV cache!
// Grid: (8 kv_heads, 1, 1), TG: 128 threads (1 thread per head_dim element d in 0..127!)
// Processes all M tokens sequentially in registers (conv_state lives in 3 float registers!)
// ZERO intermediate buffer! Exact conv state update!
struct KvSconvParams {
    uint M;
    uint pos_start;
    uint kv_cap;      // 2048 for SWA ring buffer, max_seq for Global
    uint is_ring;     // 1 for SWA (& (kv_cap-1)), 0 for Global
    uint is_key;      // 1 -> L2 clip, 0 -> unweighted RMSNorm
    float threshold;  // 22.627416997969522f
    float eps;        // 1e-6f
};

kernel void fused_kv_sconv_static_cache(
    device const ushort* raw_in     [[buffer(0)]], // [M, 1024] BF16
    device const ushort* conv_w     [[buffer(1)]], // [1024, 4] BF16 (t-3, t-2, t-1, t)
    device ushort*       conv_state [[buffer(2)]], // [3, 1024] BF16
    device ushort*       kv_cache   [[buffer(3)]], // [8, kv_cap, 128] BF16
    constant KvSconvParams& p       [[buffer(4)]],
    uint h   [[threadgroup_position_in_grid]],
    uint d   [[thread_position_in_threadgroup]], // 0..127
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint c = h * 128 + d;
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    float s0 = bf16_to_f32(conv_state[0 * 1024 + c]);
    float s1 = bf16_to_f32(conv_state[1 * 1024 + c]);
    float s2 = bf16_to_f32(conv_state[2 * 1024 + c]);

    constexpr float sqrt5 = 2.2360679774997898f;
    threadgroup float buf[4];

    for (uint m = 0; m < p.M; ++m) {
        float x = bf16_to_f32(raw_in[size_t(m) * 1024 + c]);
        // Reference runs conv in BF16 weight dtype, then adds residual in FP32
        float conv_val = bf16_to_f32(f32_to_bf16(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x));
        float out_f = metal::precise::divide(conv_val + x, sqrt5);
        // Cast to BF16 as module boundary before norm/clip
        float v = bf16_to_f32(f32_to_bf16(out_f));

        // Shift conv state registers
        s0 = s1; s1 = s2; s2 = x;

        // Per-head reduction across 128 threads (4 simdgroups)
        float sq = simd_sum(v * v);
        if (lane == 0) buf[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = buf[0] + buf[1] + buf[2] + buf[3];

        float normed;
        if (p.is_key) {
            float nrm = metal::precise::sqrt(tot);
            float sc = min(metal::precise::divide(p.threshold, nrm + 1e-6f), 1.0f);
            normed = v * sc;
        } else {
            normed = v * metal::precise::rsqrt(tot * (1.0f / 128.0f) + p.eps);
        }

        uint pos = p.pos_start + m;
        uint slot = p.is_ring ? (pos & (p.kv_cap - 1)) : pos;
        kv_cache[(size_t(h) * p.kv_cap + slot) * 128 + d] = f32_to_bf16(normed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    conv_state[0 * 1024 + c] = f32_to_bf16(s0);
    conv_state[1 * 1024 + c] = f32_to_bf16(s1);
    conv_state[2 * 1024 + c] = f32_to_bf16(s2);
}

// Dynamic SConv (Full Attention layers 5, 11, 17, 23) + L2 clip / V-RMSNorm -> KV cache!
// static_w: [4, 1024] BF16 where lag 0 = current token t, lag 1 = t-1, lag 2 = t-2, lag 3 = t-3!
// dyn_w:    [M, 8, 4] FP32 where lag 0 = current token t!
kernel void fused_kv_sconv_dynamic_cache(
    device const ushort* raw_in     [[buffer(0)]], // [M, 1024] BF16
    device const ushort* static_w   [[buffer(1)]], // [4, 1024] BF16
    device const ushort* dyn_w      [[buffer(2)]], // [M, 32] BF16 (8 heads x 4 lags)
    device ushort*       conv_state [[buffer(3)]], // [3, 1024] BF16 (t-3, t-2, t-1)
    device ushort*       kv_cache   [[buffer(4)]], // [8, kv_cap, 128] BF16
    constant KvSconvParams& p       [[buffer(5)]],
    uint h   [[threadgroup_position_in_grid]],
    uint d   [[thread_position_in_threadgroup]], // 0..127
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint c = h * 128 + d;
    float sw0 = bf16_to_f32(static_w[0 * 1024 + c]); // lag 0 (t)
    float sw1 = bf16_to_f32(static_w[1 * 1024 + c]); // lag 1 (t-1)
    float sw2 = bf16_to_f32(static_w[2 * 1024 + c]); // lag 2 (t-2)
    float sw3 = bf16_to_f32(static_w[3 * 1024 + c]); // lag 3 (t-3)

    float s_tm3 = bf16_to_f32(conv_state[0 * 1024 + c]);
    float s_tm2 = bf16_to_f32(conv_state[1 * 1024 + c]);
    float s_tm1 = bf16_to_f32(conv_state[2 * 1024 + c]);

    constexpr float inv_sqrt9 = 1.0f / 3.0f;
    threadgroup float buf[4];

    for (uint m = 0; m < p.M; ++m) {
        float x = bf16_to_f32(raw_in[size_t(m) * 1024 + c]);
        device const ushort* dw = dyn_w + size_t(m) * 32 + h * 4;
        float conv_val = (sw0 + bf16_to_f32(dw[0])) * x
                       + (sw1 + bf16_to_f32(dw[1])) * s_tm1
                       + (sw2 + bf16_to_f32(dw[2])) * s_tm2
                       + (sw3 + bf16_to_f32(dw[3])) * s_tm3;
        float out_f = (conv_val + x) * inv_sqrt9;
        float v = bf16_to_f32(f32_to_bf16(out_f));

        s_tm3 = s_tm2; s_tm2 = s_tm1; s_tm1 = x;

        float sq = simd_sum(v * v);
        if (lane == 0) buf[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = buf[0] + buf[1] + buf[2] + buf[3];

        float normed;
        if (p.is_key) {
            float nrm = metal::precise::sqrt(tot);
            float sc = min(p.threshold / (nrm + 1e-6f), 1.0f);
            normed = v * sc;
        } else {
            normed = v / metal::precise::sqrt(tot / 128.0f + p.eps);
        }

        uint pos = p.pos_start + m;
        kv_cache[(size_t(h) * p.kv_cap + pos) * 128 + d] = f32_to_bf16(normed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    conv_state[0 * 1024 + c] = f32_to_bf16(s_tm3);
    conv_state[1 * 1024 + c] = f32_to_bf16(s_tm2);
    conv_state[2 * 1024 + c] = f32_to_bf16(s_tm1);
}

// ============================================================================
// 7. Fused Q L2-Clip + Rel L2-Clip + LogScale(tau) + Rel Logits Proj [16 -> 1024]
// Grid: (24 heads, M tokens, 1), TG: 128 threads
// ============================================================================

struct QRelParams {
    uint M;
    uint pos_start;
    uint is_full;
    float q_thresh;   // 22.627416997969522f
    float rel_thresh; // 8.0f
    float log_floor;  // 8192.0f
    float log_alpha;  // 0.1f
};

#pragma clang fp contract(off)
inline float sum4_sq_nofma(float a0, float a1, float a2, float a3) {
    float s0 = a0 * a0;
    float s1 = a1 * a1;
    float s2 = a2 * a2;
    float s3 = a3 * a3;
    return ((s0 + s1) + s2) + s3;
}
inline float sum16_sq_seq_nofma(threadgroup const float* a) {
    float tot = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
        float sq = a[i] * a[i];
        tot = tot + sq;
    }
    return tot;
}
inline float msg_gate_combine_nofma(float cf, float cg, float xv, float mv) {
    float fg = metal::precise::tanh(cf);
    float mg = metal::precise::tanh(cg);
    return (1.0f - fg) * xv + mg * mv;
}
inline float dyn_sconv4_nofma(float w0, float x0, float w1, float x1, float w2, float x2, float w3, float x3) {
    float p0 = w0 * x0;
    float p1 = w1 * x1;
    float p2 = w2 * x2;
    float p3 = w3 * x3;
    return ((p0 + p1) + p2) + p3;
}
inline float compute_tau_nofma(uint pos, float log_floor, float log_alpha) {
    float ratio = max(metal::precise::divide(float(pos + 1u), log_floor), 1.0f);
    float lg = metal::precise::log(ratio);
    float scaled = log_alpha * lg;
    return 1.0f + scaled;
}
#pragma clang fp contract(on)

kernel void fused_q_rel_prep(
    device const ushort* q_raw    [[buffer(0)]], // [M, 3072] BF16
    device const ushort* r_raw    [[buffer(1)]], // [M, 384] BF16
    device const ushort* q_scale  [[buffer(2)]], // [24, 128] BF16
    device const ushort* r_scale  [[buffer(3)]], // [24, 16] BF16
    device const ushort* rel_proj [[buffer(4)]], // [16, 1024] BF16
    device ushort*       q_out    [[buffer(5)]], // [M, 24, 128] BF16
    device ushort*       rel_out  [[buffer(6)]], // [M, 24, 1024] BF16
    constant QRelParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = head (0..23), y = m (0..M-1)
    uint  tid  [[thread_index_in_threadgroup]], // 0..127
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint m = tgid.y;
    float tau = 1.0f;
    if (p.is_full) {
        tau = compute_tau_nofma(p.pos_start + m, p.log_floor, p.log_alpha);
    }

    // 1) Q scaled L2 clip + optional tau (exact 32-lane no-FMA float4 sum matching MLX reduce_row!)
    uint qidx = h * 128 + tid;
    float qv = bf16_to_f32(q_raw[size_t(m) * 3072 + qidx]) * bf16_to_f32(q_scale[qidx]);
    threadgroup float qbuf[128];
    threadgroup float tg_qtot;
    qbuf[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float ss = sum4_sq_nofma(qbuf[lane * 4u + 0u], qbuf[lane * 4u + 1u],
                                 qbuf[lane * 4u + 2u], qbuf[lane * 4u + 3u]);
        float tot = simd_sum(ss);
        if (lane == 0u) tg_qtot = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qnorm = metal::precise::sqrt(tg_qtot);
    float qclip = qv * min(metal::precise::divide(p.q_thresh, qnorm + 1e-6f), 1.0f);
    // Match reference: cast to BF16 after clip, then multiply tau in FP32 if full
    if (p.is_full) {
        qclip = bf16_to_f32(f32_to_bf16(qclip)) * tau;
    }
    q_out[(size_t(m) * 24 + h) * 128 + tid] = f32_to_bf16(qclip);

    // 2) Rel scaled L2 clip (exact 1-thread sequential no-FMA matching MLX row_reduce_small D=16!)
    threadgroup float rel_s[16];
    threadgroup float tg_rtot;
    if (tid < 16u) {
        uint ridx = h * 16u + tid;
        rel_s[tid] = bf16_to_f32(r_raw[size_t(m) * 384u + ridx]) * bf16_to_f32(r_scale[ridx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_rtot = sum16_sq_seq_nofma(rel_s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float rv = rel_s[tid];
        float rnorm = metal::precise::sqrt(tg_rtot);
        float rclip = rv * min(metal::precise::divide(p.rel_thresh, rnorm + 1e-6f), 1.0f);
        rclip = bf16_to_f32(f32_to_bf16(rclip));
        if (p.is_full) {
            rclip = bf16_to_f32(f32_to_bf16(rclip * tau));
        }
        rel_s[tid] = rclip;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) Compute rel_out[m, h, 0..1023] = rel_s[16] @ rel_proj[16, 1024]
    device ushort* rdst = rel_out + (size_t(m) * 24 + h) * 1024;
    for (uint col = tid; col < 1024; col += 128) {
        float acc = 0.0f;
        for (uint r = 0; r < 16; ++r) {
            acc += rel_s[r] * bf16_to_f32(rel_proj[r * 1024 + col]);
        }
        rdst[col] = f32_to_bf16(acc);
    }
}

// P5a: Exact Q/Rel Clip-Only for Prefill (outputs rel_clipped[M*24, 16] BF16 for hardware MMA rel_proj_mma_pf!)
kernel void q_rel_clip_pf(
    device const ushort* q_raw       [[buffer(0)]], // [M, 3072] BF16
    device const ushort* r_raw       [[buffer(1)]], // [M, 384] BF16
    device const ushort* q_scale     [[buffer(2)]], // [24, 128] BF16
    device const ushort* r_scale     [[buffer(3)]], // [24, 16] BF16
    device ushort*       q_out       [[buffer(4)]], // [M, 24, 128] BF16
    device ushort*       rel_clipped [[buffer(5)]], // [M*24, 16] BF16
    constant QRelParams& p           [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = head (0..23), y = m (0..M-1)
    uint  tid  [[thread_index_in_threadgroup]], // 0..127
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint m = tgid.y;
    float tau = 1.0f;
    if (p.is_full) {
        tau = compute_tau_nofma(p.pos_start + m, p.log_floor, p.log_alpha);
    }

    uint qidx = h * 128u + tid;
    float qv = bf16_to_f32(q_raw[size_t(m) * 3072u + qidx]) * bf16_to_f32(q_scale[qidx]);
    threadgroup float qbuf[128];
    threadgroup float tg_qtot;
    qbuf[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float ss = sum4_sq_nofma(qbuf[lane * 4u + 0u], qbuf[lane * 4u + 1u],
                                 qbuf[lane * 4u + 2u], qbuf[lane * 4u + 3u]);
        float tot = simd_sum(ss);
        if (lane == 0u) tg_qtot = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qnorm = metal::precise::sqrt(tg_qtot);
    float qclip = qv * min(metal::precise::divide(p.q_thresh, qnorm + 1e-6f), 1.0f);
    if (p.is_full) {
        qclip = bf16_to_f32(f32_to_bf16(qclip)) * tau;
    }
    q_out[(size_t(m) * 24u + h) * 128u + tid] = f32_to_bf16(qclip);

    threadgroup float rel_s[16];
    threadgroup float tg_rtot;
    if (tid < 16u) {
        uint ridx = h * 16u + tid;
        rel_s[tid] = bf16_to_f32(r_raw[size_t(m) * 384u + ridx]) * bf16_to_f32(r_scale[ridx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_rtot = sum16_sq_seq_nofma(rel_s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float rv = rel_s[tid];
        float rnorm = metal::precise::sqrt(tg_rtot);
        float rclip = rv * min(metal::precise::divide(p.rel_thresh, rnorm + 1e-6f), 1.0f);
        ushort rbf = f32_to_bf16(rclip);
        if (p.is_full) {
            rbf = f32_to_bf16(bf16_to_f32(rbf) * tau);
        }
        rel_clipped[(size_t(m) * 24u + h) * 16u + tid] = rbf;
    }
}

// ============================================================================
// 8. Attention Core (Split-KV Decode/Verify & Banded FlashAttention Prefill)
// BOTH fuse `sigmoid(gate) * attn_out` directly into output [M, 3072] BF16!
// ============================================================================

struct AttnParams {
    uint M;
    uint pos_start;
    uint kv_cap;      // 2048 for SWA ring, max_seq for Global
    uint is_ring;     // 1 for SWA (window=1024), 0 for Global
    uint window;      // 1024 for SWA, 0 for Global
    uint num_splits;  // >= 1
    float scale;      // 1 / sqrt(128) = 0.08838834764831845f
};

// ZERO-BARRIER SIMDGROUP Split-KV Decode/Verify Attention!
// Grid: (num_splits, 24 heads, M tokens), TG: 128 threads (4 simdgroups)
// Each simdgroup has 32 lanes holding float4 (4 dims -> 128 head_dim).
// The 4 simdgroups stride over keys (kpos += 4) with ZERO threadgroup_barriers in the inner loop!
// Only ONE single TG barrier at the very end merges the 4 simdgroups!
kernel void flash_attn_decode_splitkv(
    device const ushort* Q        [[buffer(0)]], // [M, 24, 128] BF16
    device const ushort* K_cache  [[buffer(1)]], // [8, kv_cap, 128] BF16
    device const ushort* V_cache  [[buffer(2)]], // [8, kv_cap, 128] BF16
    device const ushort* rel_bias [[buffer(3)]], // [M, 24, 1024] BF16
    device const ushort* sinks    [[buffer(4)]], // [M, 24] BF16
    device const ushort* gate     [[buffer(5)]], // [M, 3072] BF16
    device ushort*       out      [[buffer(6)]], // [M, 3072] BF16 (used directly when num_splits==1)
    device float*        part_out [[buffer(7)]], // [M, 24, num_splits, 128] FP32
    device float*        part_ml  [[buffer(8)]], // [M, 24, num_splits, 2] FP32 (max, sum)
    constant AttnParams& p        [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=split, y=head, z=m
    uint  tid  [[thread_index_in_threadgroup]],  // 0..127
    uint  lane [[thread_index_in_simdgroup]],    // 0..31
    uint  sg   [[simdgroup_index_in_threadgroup]] // 0..3
) {
    uint split = tgid.x;
    uint h     = tgid.y;
    uint m     = tgid.z;
    uint kvh   = h / 3;

    uint q_pos = p.pos_start + m;
    uint k_begin = (p.window > 0 && q_pos >= p.window) ? (q_pos - p.window + 1) : 0;
    uint k_end   = q_pos + 1;
    uint total_k = k_end - k_begin;

    uint chunk = (total_k + p.num_splits - 1) / p.num_splits;
    uint s_begin = k_begin + split * chunk;
    uint s_end   = min(k_end, s_begin + chunk);

    // Load 4 query elements per lane (32 * 4 = 128 head_dim!)
    ushort4 qb = ((device const ushort4*)(Q + (size_t(m) * 24 + h) * 128))[lane];
    float4 q4 = float4(bf16_to_f32(qb.x), bf16_to_f32(qb.y), bf16_to_f32(qb.z), bf16_to_f32(qb.w)) * p.scale;

    device const ushort* kh = K_cache + size_t(kvh) * p.kv_cap * 128;
    device const ushort* vh = V_cache + size_t(kvh) * p.kv_cap * 128;
    device const ushort* rb = rel_bias + (size_t(m) * 24 + h) * 1024;
    uint mask_ring = p.kv_cap - 1;

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float4 acc4 = float4(0.0f);

    if (split == 0 && sg == 0) {
        row_max = bf16_to_f32(sinks[size_t(m) * 24 + h]);
        row_sum = 1.0f;
    }

    // ZERO BARRIERS IN THE ENTIRE KV LOOP!
    for (uint kpos = s_begin + sg; kpos < s_end; kpos += 4) {
        uint slot = p.is_ring ? (kpos & mask_ring) : kpos;
        ushort4 kb = ((device const ushort4*)(kh + size_t(slot) * 128))[lane];
        float4 k4 = float4(bf16_to_f32(kb.x), bf16_to_f32(kb.y), bf16_to_f32(kb.z), bf16_to_f32(kb.w));
        float score = simd_sum(dot(q4, k4));

        uint dist = q_pos - kpos;
        if (dist < 1024) {
            score += bf16_to_f32(rb[dist]);
        }

        float new_max = max(row_max, score);
        float alpha = (row_max == -INFINITY) ? 0.0f : metal::exp(row_max - new_max);
        float w = metal::exp(score - new_max);
        row_sum = row_sum * alpha + w;
        row_max = new_max;

        ushort4 vb = ((device const ushort4*)(vh + size_t(slot) * 128))[lane];
        float4 v4 = float4(bf16_to_f32(vb.x), bf16_to_f32(vb.y), bf16_to_f32(vb.z), bf16_to_f32(vb.w));
        acc4 = acc4 * alpha + w * v4;
    }

    // Merge the 4 simdgroups in TG memory with ONE single barrier!
    threadgroup float sg_max[4];
    threadgroup float sg_sum[4];
    threadgroup float sg_acc[4][128];

    if (lane == 0) {
        sg_max[sg] = row_max;
        sg_sum[sg] = row_sum;
    }
    sg_acc[sg][lane * 4 + 0] = acc4.x;
    sg_acc[sg][lane * 4 + 1] = acc4.y;
    sg_acc[sg][lane * 4 + 2] = acc4.z;
    sg_acc[sg][lane * 4 + 3] = acc4.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each thread d = tid (0..127) merges across the 4 simdgroups!
    float gmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float gsum = 0.0f;
    float gacc = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        if (sg_sum[s] > 0.0f) {
            float fac = metal::exp(sg_max[s] - gmax);
            gsum += sg_sum[s] * fac;
            gacc += sg_acc[s][tid] * fac;
        }
    }

    if (p.num_splits == 1) {
        float val = bf16_to_f32(f32_to_bf16(metal::precise::divide(gacc, gsum)));
        float gv = bf16_to_f32(gate[size_t(m) * 3072 + h * 128 + tid]);
        out[size_t(m) * 3072 + h * 128 + tid] = f32_to_bf16(val * fast_sigmoid(gv));
    } else {
        size_t base = ((size_t(m) * 24 + h) * p.num_splits + split);
        part_out[base * 128 + tid] = gacc;
        if (tid == 0) {
            part_ml[base * 2 + 0] = gmax;
            part_ml[base * 2 + 1] = gsum;
        }
    }
}

kernel void flash_attn_splitkv_reduce_gated(
    device const float*  part_out [[buffer(0)]], // [M, 24, num_splits, 128]
    device const float*  part_ml  [[buffer(1)]], // [M, 24, num_splits, 2]
    device const ushort* gate     [[buffer(2)]], // [M, 3072] BF16
    device ushort*       out      [[buffer(3)]], // [M, 3072] BF16
    constant AttnParams& p        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x=head, y=m
    uint  d    [[thread_index_in_threadgroup]] // 0..127
) {
    uint h = tgid.x;
    uint m = tgid.y;
    size_t base = (size_t(m) * 24 + h) * p.num_splits;

    float gmax = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) {
        gmax = max(gmax, part_ml[(base + s) * 2 + 0]);
    }
    float gsum = 0.0f;
    float acc = 0.0f;
    for (uint s = 0; s < p.num_splits; ++s) {
        float sm = part_ml[(base + s) * 2 + 0];
        float sl = part_ml[(base + s) * 2 + 1];
        if (sl > 0.0f) {
            float fac = metal::exp(sm - gmax);
            gsum += sl * fac;
            acc  += part_out[(base + s) * 128 + d] * fac;
        }
    }
    float val = bf16_to_f32(f32_to_bf16(metal::precise::divide(acc, gsum)));
    float gv = bf16_to_f32(gate[size_t(m) * 3072 + h * 128 + d]);
    out[size_t(m) * 3072 + h * 128 + d] = f32_to_bf16(val * fast_sigmoid(gv));
}

// Banded FlashAttention Prefill using Apple8 simdgroup_float8x8!
// BQ = 32 (4 simdgroups x 8 queries each), BK = 16, D = 128
// Strictly skips keys outside [first_diag - WINDOW + 1, last_diag] for SWA layers -> O(L * 1024)!
// Fuses sigmoid(gate) directly into output write!
kernel void flash_attn_prefill_banded(
    device const ushort* Q        [[buffer(0)]], // [M, 24, 128] BF16
    device const ushort* K_cache  [[buffer(1)]], // [8, kv_cap, 128] BF16
    device const ushort* V_cache  [[buffer(2)]], // [8, kv_cap, 128] BF16
    device const ushort* rel_bias [[buffer(3)]], // [M, 24, 1024] BF16
    device const ushort* sinks    [[buffer(4)]], // [M, 24] BF16
    device const ushort* gate     [[buffer(5)]], // [M, 3072] BF16
    device ushort*       out      [[buffer(6)]], // [M, 3072] BF16
    constant AttnParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = q_block (M/32), y = head (0..23)
    uint  tid  [[thread_index_in_threadgroup]], // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]]       // 0..31
) {
    constexpr int BQ = 32;
    constexpr int BK = 16;
    constexpr int D  = 128;
    constexpr float LOG2E = 1.4426950408889634f;

    int h   = int(tgid.y);
    int kvh = h / 3;
    int q0  = int(tgid.x) * BQ;
    int M   = int(p.M);
    int pos_start = int(p.pos_start);

    // Apple8 simdgroup 8x8 fragment lane mapping
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + int(fm);
    const bool row_ok = row < M;
    const int q_pos = pos_start + row;

    // Ks[D * LDK] = 128*20*2 = 5120 bytes (half) or 10240 (float).
    // Wait: use half in Ks/Vs like mlx-lm (Q,K clipped to 22.6, V unit RMS -> exact within FP16!)
    // Total TG memory: 128*24*2 + 16*136*2 = 6144 + 4352 = 10.5 KB (< 32 KB limit -> 3 TGs/core!)
    constexpr int LDK_H = BK + 8; // 24
    constexpr int LDV_H = D + 8;  // 136
    threadgroup half Ks[D * LDK_H];
    threadgroup half Vs[BK * LDV_H];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            device const ushort* qp = Q + (size_t(row) * 24 + h) * D + db * 8 + fn;
            qv = half2(bf16_to_f32(qp[0]), bf16_to_f32(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float row_max = row_ok ? (bf16_to_f32(sinks[size_t(row) * 24 + h]) * LOG2E) : 0.0f;
    float row_sum = 1.0f;
    const float qscale = p.scale * LOG2E;
    device const ushort* bias = rel_bias + (size_t(row_ok ? row : 0) * 24 + h) * 1024;
    device const ushort* kh = K_cache + size_t(kvh) * p.kv_cap * D;
    device const ushort* vh = V_cache + size_t(kvh) * p.kv_cap * D;

    int first_diag = pos_start + q0;
    int last_diag  = pos_start + min(q0 + BQ, M) - 1;
    int first_key  = (p.window > 0) ? max(0, first_diag - int(p.window) + 1) : 0;

    for (int k0 = first_key; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * D / 4; c += 128) {
            int r = c / (D / 4);
            int col = (c % (D / 4)) * 4;
            int kpos = k0 + r;
            ushort4 kv = ushort4(0), vv = ushort4(0);
            if (kpos >= first_key && kpos <= last_diag) {
                uint slot = p.is_ring ? (uint(kpos) & (p.kv_cap - 1)) : uint(kpos);
                kv = *(device const ushort4*)(kh + size_t(slot) * D + col);
                vv = *(device const ushort4*)(vh + size_t(slot) * D + col);
            }
            Ks[(col + 0) * LDK_H + r] = half(bf16_to_f32(kv.x));
            Ks[(col + 1) * LDK_H + r] = half(bf16_to_f32(kv.y));
            Ks[(col + 2) * LDK_H + r] = half(bf16_to_f32(kv.z));
            Ks[(col + 3) * LDK_H + r] = half(bf16_to_f32(kv.w));
            Vs[r * LDV_H + col + 0] = half(bf16_to_f32(vv.x));
            Vs[r * LDV_H + col + 1] = half(bf16_to_f32(vv.y));
            Vs[r * LDV_H + col + 2] = half(bf16_to_f32(vv.z));
            Vs[r * LDV_H + col + 3] = half(bf16_to_f32(vv.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= M) continue;

        simdgroup_float8x8 scores[2];
        for (int kb = 0; kb < 2; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + db * 8 * LDK_H + kb * 8, LDK_H);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        float tile_max = -INFINITY;
        for (int kb = 0; kb < 2; ++kb) {
            for (int e = 0; e < 2; ++e) {
                int kpos = k0 + kb * 8 + int(fn) + e;
                int dist = q_pos - kpos;
                bool visible = row_ok && (dist >= 0) && (kpos >= 0)
                    && (p.window == 0 || dist < int(p.window));
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (dist < 1024) {
                        s += bf16_to_f32(bias[dist]) * LOG2E;
                    }
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        float new_max = max(row_max, tile_max);
        float factor = fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[2];
        for (int kb = 0; kb < 2; ++kb) {
            for (int e = 0; e < 2; ++e) {
                float pr = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(pr);
                tile_sum += pr;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < 2; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV_H + db * 8, LDV_H);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device const ushort* gp = gate + size_t(row) * 3072 + h * D;
        device ushort* op = out + size_t(row) * 3072 + h * D;
        const bool out_f16 = (p.M >= 128u);
        for (int db = 0; db < D / 8; ++db) {
            uint c0 = db * 8 + fn;
            uint c1 = c0 + 1;
            float a0 = bf16_to_f32(f32_to_bf16(metal::precise::divide(acc[db].thread_elements()[0], row_sum)));
            float a1 = bf16_to_f32(f32_to_bf16(metal::precise::divide(acc[db].thread_elements()[1], row_sum)));
            ushort b0 = f32_to_bf16(a0 * fast_sigmoid(bf16_to_f32(gp[c0])));
            ushort b1 = f32_to_bf16(a1 * fast_sigmoid(bf16_to_f32(gp[c1])));
            op[c0] = out_f16 ? as_type<ushort>(half(bf16_to_f32(b0) * 128.0f)) : b0;
            op[c1] = out_f16 ? as_type<ushort>(half(bf16_to_f32(b1) * 128.0f)) : b1;
        }
    }
}

// P4: Pass-1 Pure-Far Global Prefill FlashAttention (1 Q-head, BQ=32, BK=16, TG=128, 9.47KB = 3 TGs/core, maxTG=768!)
// P7a: 0-ULP Bit-Exact Pass-1 Far Global FlashAttention (BQ=64, BK=48 [3x16], TG=256, 128-bit bf8 loads, nsp=1 -> -40ms @32K!)
// Processes k0 in [0, k_far_limit) where dist >= 1024 (no rel_bias/window/ring/causal branches!),
// writing partial FP32 acc[M, 24, 128] and ml[M, 24, 2] for Pass-2 near/causal completion!
kernel void flash_attn_prefill_far_1h(
    device const ushort* Q        [[buffer(0)]], // [M, 24, 128] BF16
    device const ushort* K_cache  [[buffer(1)]], // [8, kv_cap, 128] BF16
    device const ushort* V_cache  [[buffer(2)]], // [8, kv_cap, 128] BF16
    device const ushort* sinks    [[buffer(3)]], // [M, 24] BF16
    device float*        acc_out  [[buffer(4)]], // [M, 24, 128] FP32
    device float*        ml_out   [[buffer(5)]], // [M, 24, 2] FP32 (row_max, row_sum)
    constant AttnParams& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = q_block (ceil(M/64)), y = h (0..23)
    uint  tid  [[thread_index_in_threadgroup]],  // 0..255
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]]       // 0..31
) {
    constexpr int BQ = 64, TG = 256, BK = 48, D = 128, LDK = 52, LDV = 136;
    constexpr float LOG2E = 1.4426950408889634f;

    int h = int(tgid.y), kvh = h / 3, q_warp = int(sg);
    int M = int(p.M), pos_start = int(p.pos_start);
    int nqb = (M + BQ - 1) / BQ;
    int q0 = ((nqb - 1) - int(tgid.x)) * BQ;
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + q_warp * 8 + int(fm);
    const bool row_ok = row < M;
    const float qscale = p.scale * LOG2E;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            device const ushort* qp = Q + (size_t(row) * 24 + h) * D + db * 8 + fn;
            qv = half2(bf16_to_f32(qp[0]), bf16_to_f32(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float row_max = row_ok ? (bf16_to_f32(sinks[size_t(row) * 24 + h]) * LOG2E) : 0.0f;
    float row_sum = 1.0f;
    device const ushort* kh = K_cache + size_t(kvh) * p.kv_cap * D;
    device const ushort* vh = V_cache + size_t(kvh) * p.kv_cap * D;
    int first_diag = pos_start + q0;
    int k_far_limit = (first_diag >= 1023 + BK) ? (((first_diag - 1023) / BK) * BK) : 0;
    const int r0 = int(tid) >> 4, col = (int(tid) & 15) << 3;

    for (int k0 = 0; k0 < k_far_limit; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int r = r0 + it * 16;
            uint4 kv = *(device const uint4*)(kh + size_t(k0 + r) * D + col);
            uint4 vv = *(device const uint4*)(vh + size_t(k0 + r) * D + col);
            half4 hk0 = half4(as_type<bfloat4>(kv.xy));
            half4 hk1 = half4(as_type<bfloat4>(kv.zw));
            Ks[(col + 0) * LDK + r] = hk0.x; Ks[(col + 1) * LDK + r] = hk0.y;
            Ks[(col + 2) * LDK + r] = hk0.z; Ks[(col + 3) * LDK + r] = hk0.w;
            Ks[(col + 4) * LDK + r] = hk1.x; Ks[(col + 5) * LDK + r] = hk1.y;
            Ks[(col + 6) * LDK + r] = hk1.z; Ks[(col + 7) * LDK + r] = hk1.w;
            *(threadgroup half4*)(&Vs[r * LDV + col + 0]) = half4(as_type<bfloat4>(vv.xy));
            *(threadgroup half4*)(&Vs[r * LDV + col + 4]) = half4(as_type<bfloat4>(vv.zw));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int sub = 0; sub < 3; ++sub) {
            int ks = sub * 16;
            simdgroup_float8x8 scores[2];
            scores[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            scores[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k0f, k1f;
                simdgroup_load(k0f, Ks + (db * 8) * LDK + ks + 0, LDK);
                simdgroup_load(k1f, Ks + (db * 8) * LDK + ks + 8, LDK);
                simdgroup_multiply_accumulate(scores[0], q_frag[db], k0f, scores[0]);
                simdgroup_multiply_accumulate(scores[1], q_frag[db], k1f, scores[1]);
            }
            float tile_max = -INFINITY;
            for (int kb = 0; kb < 2; ++kb)
                for (int e = 0; e < 2; ++e) {
                    float s = row_ok ? (scores[kb].thread_elements()[e] * qscale) : -INFINITY;
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
            float new_max = max(row_max, tile_max);
            float factor = fast::exp2(row_max - new_max);
            float tile_sum = 0.0f;
            simdgroup_half8x8 probs[2];
            for (int kb = 0; kb < 2; ++kb)
                for (int e = 0; e < 2; ++e) {
                    float pr = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                    probs[kb].thread_elements()[e] = half(pr);
                    tile_sum += pr;
                }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 8);
            row_sum = row_sum * factor + tile_sum;
            row_max = new_max;

            for (int db = 0; db < D / 8; ++db) {
                acc[db].thread_elements()[0] *= factor;
                acc[db].thread_elements()[1] *= factor;
                simdgroup_half8x8 v0f, v1f;
                simdgroup_load(v0f, Vs + (ks + 0) * LDV + db * 8, LDV);
                simdgroup_load(v1f, Vs + (ks + 8) * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[0], v0f, acc[db]);
                simdgroup_multiply_accumulate(acc[db], probs[1], v1f, acc[db]);
            }
        }
    }

    if (row_ok) {
        device float* ap = acc_out + (size_t(row) * 24 + h) * D;
        for (int db = 0; db < D / 8; ++db) {
            uint c0 = db * 8 + fn;
            ap[c0]     = acc[db].thread_elements()[0];
            ap[c0 + 1] = acc[db].thread_elements()[1];
        }
        if (fn == 0) {
            device float* mlp = ml_out + (size_t(row) * 24 + h) * 2;
            mlp[0] = row_max;
            mlp[1] = row_sum;
        }
    }
}

// P7a: Pass-2 Near/Causal Completion after Split-K BQ=64 BK=48 flash_attn_prefill_far_1h (Global pos_start >= 2048 only!)
kernel void flash_attn_prefill_near_gqa3(
    device const ushort* Q        [[buffer(0)]],
    device const ushort* K_cache  [[buffer(1)]],
    device const ushort* V_cache  [[buffer(2)]],
    device const ushort* rel_bias [[buffer(3)]],
    device const ushort* gate     [[buffer(4)]],
    device ushort*       out      [[buffer(5)]],
    constant AttnParams& p        [[buffer(6)]],
    device const float*  far_acc  [[buffer(7)]],
    device const float*  far_ml   [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr int BQ = 16, TG = 192, BK = 16, D = 128, LDK = 20, LDV = 136;
    constexpr float LOG2E = 1.4426950408889634f;
    int kvh = int(tgid.y), h = kvh * 3 + (int(sg) >> 1), q_warp = int(sg) & 1;
    int q0 = int(tgid.x) * BQ, M = int(p.M), pos_start = int(p.pos_start);
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + q_warp * 8 + int(fm);
    const bool row_ok = row < M;
    const int q_pos = pos_start + row;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            device const ushort* qp = Q + (size_t(row) * 24 + h) * D + db * 8 + fn;
            qv = half2(bf16_to_f32(qp[0]), bf16_to_f32(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }

    simdgroup_float8x8 acc[D / 8];
    float row_max = 0.0f, row_sum = 1.0f;
    if (row_ok) {
        device const float* ap0 = far_acc + (size_t(row) * 24 + h) * D;
        for (int db = 0; db < D / 8; ++db) {
            uint c0 = db * 8 + fn;
            acc[db].thread_elements()[0] = ap0[c0];
            acc[db].thread_elements()[1] = ap0[c0 + 1];
        }
        device const float* mlp0 = far_ml + (size_t(row) * 24 + h) * 2;
        row_max = mlp0[0];
        row_sum = mlp0[1];
    } else {
        for (int db = 0; db < D / 8; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const float qscale = p.scale * LOG2E;
    device const ushort* bias = rel_bias + (size_t(row_ok ? row : 0) * 24 + h) * 1024;
    device const ushort* kh = K_cache + size_t(kvh) * p.kv_cap * D;
    device const ushort* vh = V_cache + size_t(kvh) * p.kv_cap * D;
    int last_diag = pos_start + min(q0 + BQ, M) - 1;
    int fd_p1 = pos_start + (q0 & ~63);
    int k_start = (fd_p1 >= 1023 + 48) ? (((fd_p1 - 1023) / 48) * 48) : 0;
    const bool warp_active = (q0 + q_warp * 8 < M);

    for (int k0 = k_start; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * D / 4; c += TG) {
            int r = c >> 5, col = (c & 31) << 2, kpos = k0 + r;
            ushort4 kv = ushort4(0), vv = ushort4(0);
            if (kpos <= last_diag) {
                kv = *(device const ushort4*)(kh + size_t(kpos) * D + col);
                vv = *(device const ushort4*)(vh + size_t(kpos) * D + col);
            }
            half4 hv = half4(as_type<bfloat4>(kv));
            Ks[(col + 0) * LDK + r] = hv.x; Ks[(col + 1) * LDK + r] = hv.y;
            Ks[(col + 2) * LDK + r] = hv.z; Ks[(col + 3) * LDK + r] = hv.w;
            *(threadgroup half4*)(&Vs[r * LDV + col]) = half4(as_type<bfloat4>(vv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!warp_active) continue;

        simdgroup_float8x8 scores[2];
        scores[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        scores[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int db = 0; db < D / 8; ++db) {
            for (int kb = 0; kb < 2; ++kb) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + (db * 8) * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }
        float tile_max = -INFINITY;
        for (int kb = 0; kb < 2; ++kb) {
            for (int e = 0; e < 2; ++e) {
                int kpos = k0 + kb * 8 + int(fn) + e;
                int dist = q_pos - kpos;
                bool visible = row_ok && (dist >= 0) && (kpos >= 0);
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (dist < 1024) s += bf16_to_f32(bias[dist]) * LOG2E;
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        float new_max = max(row_max, tile_max);
        float factor = fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[2];
        for (int kb = 0; kb < 2; ++kb) {
            for (int e = 0; e < 2; ++e) {
                float pr = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(pr);
                tile_sum += pr;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < 2; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device const ushort* gp = gate + size_t(row) * 3072 + h * D;
        device ushort* op = out + size_t(row) * 3072 + h * D;
        const bool out_f16 = (p.M >= 128u);
        for (int db = 0; db < D / 8; ++db) {
            uint c0 = db * 8 + fn, c1 = c0 + 1;
            float a0 = bf16_to_f32(f32_to_bf16(metal::precise::divide(acc[db].thread_elements()[0], row_sum)));
            float a1 = bf16_to_f32(f32_to_bf16(metal::precise::divide(acc[db].thread_elements()[1], row_sum)));
            ushort b0 = f32_to_bf16(a0 * fast_sigmoid(bf16_to_f32(gp[c0])));
            ushort b1 = f32_to_bf16(a1 * fast_sigmoid(bf16_to_f32(gp[c1])));
            op[c0] = out_f16 ? as_type<ushort>(half(bf16_to_f32(b0) * 128.0f)) : b0;
            op[c1] = out_f16 ? as_type<ushort>(half(bf16_to_f32(b1) * 128.0f)) : b1;
        }
    }
}

// P4: Clean Single-Pass GQA-3 Banded Prefill FlashAttention (BQ=16, BK=16, TG=192, pre-transposed Ks[128*20]+Vs[16*136]=9.47KB, maxTG=768!)
// 0-ULP exact, ZERO register spill (3 TGs/core = 18 warps/core), -7.5ms SWA & -54ms @32K vs transpose=true!
kernel void flash_attn_prefill_banded_gqa3(
    device const ushort* Q        [[buffer(0)]], // [M, 24, 128] BF16
    device const ushort* K_cache  [[buffer(1)]], // [8, kv_cap, 128] BF16
    device const ushort* V_cache  [[buffer(2)]], // [8, kv_cap, 128] BF16
    device const ushort* rel_bias [[buffer(3)]], // [M, 24, 1024] BF16
    device const ushort* sinks    [[buffer(4)]], // [M, 24] BF16
    device const ushort* gate     [[buffer(5)]], // [M, 3072] BF16
    device ushort*       out      [[buffer(6)]], // [M, 3072] BF16
    constant AttnParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = q_block (ceil(M/16)), y = kvh (0..7)
    uint  tid  [[thread_index_in_threadgroup]],  // 0..191
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..5
    uint  lane [[thread_index_in_simdgroup]]       // 0..31
) {
    constexpr int BQ  = 16;
    constexpr int TG  = 192;
    constexpr int BK  = 16;
    constexpr int D   = 128;
    constexpr int LDK = 20;  // Ks[128 * 20] = 5.12 KB (pre-transposed [D, BK], non-transposed simdgroup_load!)
    constexpr int LDV = 136; // Vs[16 * 136] = 4.35 KB -> total 9.47 KB (3 TGs/core, maxTG=768!)
    constexpr float LOG2E = 1.4426950408889634f;

    int kvh     = int(tgid.y);
    int h       = kvh * 3 + (int(sg) >> 1);
    int q_warp  = int(sg) & 1;
    int q0      = int(tgid.x) * BQ;
    int M       = int(p.M);
    int pos_start = int(p.pos_start);

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + q_warp * 8 + int(fm);
    const bool row_ok = row < M;
    const int q_pos = pos_start + row;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            device const ushort* qp = Q + (size_t(row) * 24 + h) * D + db * 8 + fn;
            qv = half2(bf16_to_f32(qp[0]), bf16_to_f32(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float row_max = row_ok ? (bf16_to_f32(sinks[size_t(row) * 24 + h]) * LOG2E) : 0.0f;
    float row_sum = 1.0f;
    const float qscale = p.scale * LOG2E;
    device const ushort* bias = rel_bias + (size_t(row_ok ? row : 0) * 24 + h) * 1024;
    device const ushort* kh = K_cache + size_t(kvh) * p.kv_cap * D;
    device const ushort* vh = V_cache + size_t(kvh) * p.kv_cap * D;

    int first_diag = pos_start + q0;
    int last_diag  = pos_start + min(q0 + BQ, M) - 1;
    int first_key  = (p.window > 0) ? max(0, first_diag - int(p.window) + 1) : 0;
    const bool warp_active = (q0 + q_warp * 8 < M);

    for (int k0 = first_key; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * D / 4; c += TG) {
            int r = c >> 5;
            int col = (c & 31) << 2;
            int kpos = k0 + r;
            ushort4 kv = ushort4(0), vv = ushort4(0);
            if (kpos >= first_key && kpos <= last_diag) {
                uint slot = p.is_ring ? (uint(kpos) & (p.kv_cap - 1)) : uint(kpos);
                kv = *(device const ushort4*)(kh + size_t(slot) * D + col);
                vv = *(device const ushort4*)(vh + size_t(slot) * D + col);
            }
            half4 hv = half4(as_type<bfloat4>(kv));
            Ks[(col + 0) * LDK + r] = hv.x;
            Ks[(col + 1) * LDK + r] = hv.y;
            Ks[(col + 2) * LDK + r] = hv.z;
            Ks[(col + 3) * LDK + r] = hv.w;
            *(threadgroup half4*)(&Vs[r * LDV + col]) = half4(as_type<bfloat4>(vv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!warp_active) continue;

        simdgroup_float8x8 scores[2];
        scores[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        scores[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int db = 0; db < D / 8; ++db) {
            for (int kb = 0; kb < 2; ++kb) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + (db * 8) * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        float tile_max = -INFINITY;
        bool all_far = (p.window == 0) && (k0 + BK + 1023 <= first_diag);
        if (all_far) {
            for (int kb = 0; kb < 2; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    float s = row_ok ? (scores[kb].thread_elements()[e] * qscale) : -INFINITY;
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        } else {
            for (int kb = 0; kb < 2; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    int kpos = k0 + kb * 8 + int(fn) + e;
                    int dist = q_pos - kpos;
                    bool visible = row_ok && (dist >= 0) && (kpos >= 0)
                        && (p.window == 0 || dist < int(p.window));
                    float s = -INFINITY;
                    if (visible) {
                        s = scores[kb].thread_elements()[e] * qscale;
                        if (dist < 1024) s += bf16_to_f32(bias[dist]) * LOG2E;
                    }
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        float new_max = max(row_max, tile_max);
        float factor = fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[2];
        for (int kb = 0; kb < 2; ++kb) {
            for (int e = 0; e < 2; ++e) {
                float pr = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(pr);
                tile_sum += pr;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < 2; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device const ushort* gp = gate + size_t(row) * 3072 + h * D;
        device ushort* op = out + size_t(row) * 3072 + h * D;
        const bool out_f16 = (p.M >= 128u);
        for (int db = 0; db < D / 8; ++db) {
            uint c0 = db * 8 + fn;
            uint c1 = c0 + 1;
            float a0 = bf16_to_f32(f32_to_bf16(metal::precise::divide(acc[db].thread_elements()[0], row_sum)));
            float a1 = bf16_to_f32(f32_to_bf16(metal::precise::divide(acc[db].thread_elements()[1], row_sum)));
            ushort b0 = f32_to_bf16(a0 * fast_sigmoid(bf16_to_f32(gp[c0])));
            ushort b1 = f32_to_bf16(a1 * fast_sigmoid(bf16_to_f32(gp[c1])));
            op[c0] = out_f16 ? as_type<ushort>(half(bf16_to_f32(b0) * 128.0f)) : b0;
            op[c1] = out_f16 ? as_type<ushort>(half(bf16_to_f32(b1) * 128.0f)) : b1;
        }
    }
}

// ============================================================================
// 9. Post-Attention / Post-MLP SConv + Residual Update (depthwise across D=2304)
// Grid: (D / 256 = 9, 1, 1), TG: 256 threads (1 thread per channel d!)
// ============================================================================

struct PostSconvParams {
    uint M;
    uint D;
    uint add_residual_bf16; // 1 for non-boundary post-attn (res = block_res_bf16 + out)
    uint add_residual_f32;  // 1 for post-mlp (h_bf16 = bf16(res_f32 + out))
    uint out_is_bf16;       // 1 for post-mlp, 0 for post-attn (writes FP32 residual)
};

kernel void post_sconv_residual(
    device const ushort* x_in       [[buffer(0)]], // [M, D] BF16
    device const ushort* conv_w     [[buffer(1)]], // [D, 4] BF16
    device ushort*       conv_state [[buffer(2)]], // [3, D] BF16
    device const ushort* res_bf16   [[buffer(3)]], // [M, D] BF16 (block_residual)
    device const float*  res_f32    [[buffer(4)]], // [M, D] FP32 (residual)
    device float*        out_f32    [[buffer(5)]], // [M, D] FP32
    device ushort*       out_bf16   [[buffer(6)]], // [M, D] BF16
    constant PostSconvParams& p     [[buffer(7)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.D) return;
    float w0 = bf16_to_f32(conv_w[d * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[d * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[d * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[d * 4 + 3]);

    float s0 = bf16_to_f32(conv_state[0 * p.D + d]);
    float s1 = bf16_to_f32(conv_state[1 * p.D + d]);
    float s2 = bf16_to_f32(conv_state[2 * p.D + d]);
    constexpr float sqrt5 = 2.2360679774997898f;

    for (uint m = 0; m < p.M; ++m) {
        float x = bf16_to_f32(x_in[size_t(m) * p.D + d]);
        float cv = bf16_to_f32(f32_to_bf16(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
        s0 = s1; s1 = s2; s2 = x;

        if (p.add_residual_bf16) {
            out_val += bf16_to_f32(res_bf16[size_t(m) * p.D + d]);
        } else if (p.add_residual_f32) {
            out_val += res_f32[size_t(m) * p.D + d];
        }

        if (p.out_is_bf16) {
            out_bf16[size_t(m) * p.D + d] = f32_to_bf16(out_val);
        } else {
            out_f32[size_t(m) * p.D + d] = out_val;
        }
    }

    conv_state[0 * p.D + d] = f32_to_bf16(s0);
    conv_state[1 * p.D + d] = f32_to_bf16(s1);
    conv_state[2 * p.D + d] = f32_to_bf16(s2);
}

// ============================================================================
// 10. MoE Top-8 Router (FP32 logits + sigmoid + bias + top8 + route_scale=8.0)
// Grid: (M, 1, 1), TG: 128 threads (4 simdgroups; each sg computes 32 experts sequentially or 1 thread/expert)
// Wait: 128 threads where each thread computes 1 expert? NO! Better coalescing:
// 4 simdgroups (128 threads), loop over 128 experts 4 at a time -> 32 lanes coalesce X & W!
// ============================================================================

// Parallel BF16-weight MoE Router (32 TGs x 4 experts/TG -> saturates M2 Ultra 60 cores!)
// Reads router_w in native BF16 (2x less DRAM traffic), accumulates exact FP32!
kernel void moe_router_logits_bf16(
    device const ushort* X        [[buffer(0)]], // [M, 2304] BF16
    device const ushort* gate_w   [[buffer(1)]], // [128, 2304] BF16
    device float*        out_log  [[buffer(2)]], // [M, 128] FP32
    constant uint&       D        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = 0..31 (4 experts/TG), y = m
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid.x * 4 + sg;
    uint m = tgid.y;
    if (e >= 128) return;

    device const ushort4* xv = (device const ushort4*)(X + size_t(m) * D);
    device const ushort4* wv = (device const ushort4*)(gate_w + size_t(e) * D);
    uint d4 = D / 4;
    float acc = 0.0f;
    for (uint i = lane; i < d4; i += 32) {
        ushort4 xb = xv[i];
        ushort4 wb = wv[i];
        float4 xf = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w));
        float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        acc += dot(xf, wf);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        out_log[size_t(m) * 128 + e] = acc;
    }
}

kernel void moe_router_select_top8(
    device const float* logits      [[buffer(0)]], // [M, 128] FP32
    device const float* gate_bias   [[buffer(1)]], // [128] FP32
    device int*         top_idx     [[buffer(2)]], // [M, 8] int32
    device float*       top_w       [[buffer(3)]], // [M, 8] FP32
    constant float&     route_scale [[buffer(4)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]] // 0..127
) {
    threadgroup float scores[128];
    threadgroup float biased[128];
    float sc = fast_sigmoid(logits[size_t(m) * 128 + tid]);
    scores[tid] = sc;
    biased[tid] = sc + gate_bias[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int best_i[8];
        float best_b[8];
        for (int k = 0; k < 8; ++k) { best_i[k] = -1; best_b[k] = -INFINITY; }
        for (int e = 0; e < 128; ++e) {
            float b = biased[e];
            if (b > best_b[7]) {
                int pos = 7;
                while (pos > 0 && b > best_b[pos - 1]) {
                    best_b[pos] = best_b[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    --pos;
                }
                best_b[pos] = b;
                best_i[pos] = e;
            }
        }
        float wsum = 0.0f;
        float ws[8];
        for (int k = 0; k < 8; ++k) {
            ws[k] = scores[best_i[k]];
            wsum += ws[k];
        }
        float denom = wsum + 1e-20f;
        for (int k = 0; k < 8; ++k) {
            top_idx[size_t(m) * 8 + k] = best_i[k];
            top_w[size_t(m) * 8 + k]   = metal::precise::divide(ws[k], denom) * route_scale;
        }
    }
}

kernel void moe_router_top8(
    device const ushort* X          [[buffer(0)]], // [M, 2304] BF16
    device const float*  gate_w     [[buffer(1)]], // [128, 2304] FP32
    device const float*  gate_bias  [[buffer(2)]], // [128] FP32
    device int*          top_idx    [[buffer(3)]], // [M, 8] int32
    device float*        top_w      [[buffer(4)]], // [M, 8] FP32
    constant uint&       D          [[buffer(5)]],
    constant float&      route_scale [[buffer(6)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]], // 0..127
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    // Load X[m] into TG memory as float[2304] (9 KB) so all 128 experts hit TG SRAM!
    threadgroup float xs[2304];
    device const ushort* xrow = X + size_t(m) * D;
    for (uint d = tid; d < D; d += 128) {
        xs[d] = bf16_to_f32(xrow[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float scores[128];
    threadgroup float biased[128];

    // 4 simdgroups compute 32 experts each -> 100% coalesced 128-byte loads of gate_w!
    uint d4 = D / 4;
    for (uint e = sg; e < 128; e += 4) {
        device const float4* wv = (device const float4*)(gate_w + size_t(e) * D);
        float acc = 0.0f;
        for (uint i = lane; i < d4; i += 32) {
            float4 xv = *(threadgroup const float4*)(xs + i * 4);
            acc += dot(xv, wv[i]);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float sc = fast_sigmoid(acc);
            scores[e] = sc;
            biased[e] = sc + gate_bias[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 picks exact Top-8 (tiny 128-element scan, ~0.2 us!)
    if (tid == 0) {
        int best_i[8];
        float best_b[8];
        for (int k = 0; k < 8; ++k) { best_i[k] = -1; best_b[k] = -INFINITY; }
        for (int e = 0; e < 128; ++e) {
            float b = biased[e];
            if (b > best_b[7]) {
                int pos = 7;
                while (pos > 0 && b > best_b[pos - 1]) {
                    best_b[pos] = best_b[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    --pos;
                }
                best_b[pos] = b;
                best_i[pos] = e;
            }
        }
        float wsum = 0.0f;
        float ws[8];
        for (int k = 0; k < 8; ++k) {
            ws[k] = scores[best_i[k]];
            wsum += ws[k];
        }
        float denom = wsum + 1e-20f;
        for (int k = 0; k < 8; ++k) {
            top_idx[size_t(m) * 8 + k] = best_i[k];
            top_w[size_t(m) * 8 + k]   = metal::precise::divide(ws[k], denom) * route_scale;
        }
    }
}

// ============================================================================
// 11. Fused NVFP4 MoE Kernels (Layers 0..19)
// w13: [128, 2304, 1152] uint8 nibbles, scale: [128, 2304, 144] F8_E4M3, global_scale: [128] FP32
//      Even row 2*j = gate[j], Odd row 2*j+1 = up[j] -> fused SoftcappedSwiGLU!
// w2:  [128, 2304, 576] uint8 nibbles, scale: [128, 2304, 72] F8_E4M3, global_scale: [128] FP32
//      Fuses weighted reduction across all 8 experts in FP32!
// ============================================================================

// Sprint 3 E3a: 100% Bit-Exact Branchless Zero-LUT Bit-Shift NVFP4 & MXFP8 Decoders!
// Requires load-time lossless in-place nibble/byte permute:
//   NVFP4 uint32: [n0,n2,n4,n6, n1,n3,n5,n7] -> unpack_e2m1_pair gives EXACT (E2M1(even), E2M1(odd)) * 2^-14
//   E4M3FN scale: e4m3fn_fast_m8 gives EXACT E4M3FN * 2^-8 (total 2^-22, folded into gs * 4194304.0f -> 0 ULP!)
//   MXFP8 uint32: [b0,b2,b1,b3] -> unpack_e4m3_pair gives EXACT (E4M3(even), E4M3(odd)) * 2^-8 (scale * 256.0f -> 0 ULP!)
inline float2 unpack_e2m1_pair(uint v) {
    uint h = ((v & 0x00080008u) << 12) | ((v & 0x00070007u) << 9);
    return float2(as_type<half2>(h));
}

inline float e4m3fn_fast_m8(uchar b) {
    ushort h = (ushort(b & 0x80u) << 8) | (ushort(b & 0x7Fu) << 7);
    return float(as_type<half>(h));
}

inline float2 unpack_e4m3_pair(uint v) {
    uint h = ((v & 0x00800080u) << 8) | ((v & 0x007F007Fu) << 7);
    return float2(as_type<half2>(h));
}

inline float dot16_nvfp4(uint2 packed, uchar scale_u8, device const ushort* x16) {
    device const bf8* x8 = (device const bf8*)x16;
    bf8 xb0 = x8[0];
    bf8 xb1 = x8[1];
    uint w0 = packed.x;
    uint w1 = packed.y;
    float4 x0 = float4(xb0.lo), x1 = float4(xb0.hi);
    float4 x2 = float4(xb1.lo), x3 = float4(xb1.hi);
    float acc = dot(float4(unpack_e2m1_pair(w0),      unpack_e2m1_pair(w0 >> 4)),  x0)
              + dot(float4(unpack_e2m1_pair(w0 >> 8), unpack_e2m1_pair(w0 >> 12)), x1)
              + dot(float4(unpack_e2m1_pair(w1),      unpack_e2m1_pair(w1 >> 4)),  x2)
              + dot(float4(unpack_e2m1_pair(w1 >> 8), unpack_e2m1_pair(w1 >> 12)), x3);
    return acc * e4m3fn_fast_m8(scale_u8);
}

// Exact MLX fp_qmv_impl parity for M < 64 prefill:
// 32 lanes per row (values_per_thread=8, block_size=256, hardware simd_sum, NO FMA contraction)!
// Grid: (1152 / 4 = 288, 8, M), TG: 128 threads (4 simdgroups -> 4 j pairs per TG)
#pragma clang fp contract(off)
kernel void moe_w13_swiglu_nvfp4(
    device const ushort* X        [[buffer(0)]], // [M, 2304] BF16
    device const int*    top_idx  [[buffer(1)]], // [M, 8] int32
    device const uint2*  w13_q    [[buffer(2)]], // [128, 288, 72, 8] uint4
    device const uchar*  w13_s    [[buffer(3)]], // [128, 288, 72, 8] uchar2
    device const float*  w13_gs   [[buffer(4)]], // [128] FP32
    device ushort*       act_out  [[buffer(5)]], // [M, 8, 1152] BF16
    uint3 tgid [[threadgroup_position_in_grid]], // x = j_grp (0..287), y = k (0..7), z = m
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint j = tgid.x * 4u + sg; // 0..1151
    uint k = tgid.y;
    uint m = tgid.z;
    int  e = top_idx[size_t(m) * 8u + k];

    uint row_g   = 2u * j;
    uint row_blk = row_g >> 3;
    uint r8_g    = row_g & 7u;
    uint r8_u    = r8_g + 1u;
    size_t tile_off = (size_t(e) * 288u + row_blk) * 72u * 8u;
    device const uint4*  wp = (device const uint4*)w13_q + tile_off;
    device const uchar2* sp = (device const uchar2*)w13_s + tile_off;
    device const bf8*    xp = (device const bf8*)(X + size_t(m) * 2304u);

    uint is_hi8 = lane & 1u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint iter = 0u; iter < 9u; ++iter) {
        bf8 xv = xp[iter * 32u + lane];
        float4 x0 = float4(xv.lo), x1 = float4(xv.hi);
        uint b16 = iter * 16u + (lane >> 1);
        uint b32 = b16 >> 1;
        uint bh  = b16 & 1u;

        uint4  wg16 = wp[b32 * 8u + r8_g];
        uchar2 sg2  = sp[b32 * 8u + r8_g];
        uint   wg   = bh ? (is_hi8 ? wg16.w : wg16.z) : (is_hi8 ? wg16.y : wg16.x);
        float  scg  = e4m3fn_fast_m8(bh ? sg2.y : sg2.x);
        float2 w01 = unpack_e2m1_pair(wg), w23 = unpack_e2m1_pair(wg >> 4);
        float2 w45 = unpack_e2m1_pair(wg >> 8), w67 = unpack_e2m1_pair(wg >> 12);
        float dg = (x0.x * w01.x + x0.y * w01.y + x0.z * w23.x + x0.w * w23.y)
                 + (x1.x * w45.x + x1.y * w45.y + x1.z * w67.x + x1.w * w67.y);
        acc_g += scg * dg;

        uint4  wu16 = wp[b32 * 8u + r8_u];
        uchar2 su2  = sp[b32 * 8u + r8_u];
        uint   wu   = bh ? (is_hi8 ? wu16.w : wu16.z) : (is_hi8 ? wu16.y : wu16.x);
        float  scu  = e4m3fn_fast_m8(bh ? su2.y : su2.x);
        float2 u01 = unpack_e2m1_pair(wu), u23 = unpack_e2m1_pair(wu >> 4);
        float2 u45 = unpack_e2m1_pair(wu >> 8), u67 = unpack_e2m1_pair(wu >> 12);
        float du = (x0.x * u01.x + x0.y * u01.y + x0.z * u23.x + x0.w * u23.y)
                 + (x1.x * u45.x + x1.y * u45.y + x1.z * u67.x + x1.w * u67.y);
        acc_u += scu * du;
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);

    if (lane == 0u) {
        float gs = w13_gs[e];
        float g = bf16_to_f32(f32_to_bf16(acc_g * gs));
        float u = bf16_to_f32(f32_to_bf16(acc_u * gs));
        float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
        float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
        float res = g_cap * fast_sigmoid(g) * u_cap;
        act_out[(size_t(m) * 8u + k) * 1152u + j] = f32_to_bf16(res);
    }
}

// Exact MLX fp_qmv_impl parity for M < 64 prefill:
// Grid: (2304 / 4 = 576, M, 1), TG: 128 threads (4 simdgroups -> 4 rows/TG, 32 lanes/row!)
kernel void moe_w2_reduce_nvfp4(
    device const ushort* act_in  [[buffer(0)]], // [M, 8, 1152] BF16
    device const int*    top_idx [[buffer(1)]], // [M, 8] int32
    device const float*  top_w   [[buffer(2)]], // [M, 8] FP32
    device const uint2*  w2_q    [[buffer(3)]], // [128, 288, 36, 8] uint4
    device const uchar*  w2_s    [[buffer(4)]], // [128, 288, 36, 8] uchar2
    device const float*  w2_gs   [[buffer(5)]], // [128] FP32
    device ushort*       out     [[buffer(6)]], // [M, 2304] BF16
    uint2 tgid [[threadgroup_position_in_grid]], // x = row_grp (0..575), y = m
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint d = tgid.x * 4u + sg;
    uint m = tgid.y;
    uint row_blk = d >> 3;
    uint r8      = d & 7u;
    uint is_hi8  = lane & 1u;

    float prods[8];
    for (uint k = 0u; k < 8u; ++k) {
        int e = top_idx[size_t(m) * 8u + k];
        float rw = top_w[size_t(m) * 8u + k];
        size_t tile_off = (size_t(e) * 288u + row_blk) * 36u * 8u;
        device const uint4*  wp = (device const uint4*)w2_q + tile_off;
        device const uchar2* sp = (device const uchar2*)w2_s + tile_off;
        device const bf8*    ap = (device const bf8*)(act_in + (size_t(m) * 8u + k) * 1152u);

        float acc = 0.0f;
        for (uint iter = 0u; iter < 4u; ++iter) {
            bf8 xv = ap[iter * 32u + lane];
            float4 x0 = float4(xv.lo), x1 = float4(xv.hi);
            uint b16 = iter * 16u + (lane >> 1);
            uint b32 = b16 >> 1;
            uint bh  = b16 & 1u;
            uint4  w16 = wp[b32 * 8u + r8];
            uchar2 sc2 = sp[b32 * 8u + r8];
            uint   w32 = bh ? (is_hi8 ? w16.w : w16.z) : (is_hi8 ? w16.y : w16.x);
            float  sc  = e4m3fn_fast_m8(bh ? sc2.y : sc2.x);
            float2 w01 = unpack_e2m1_pair(w32), w23 = unpack_e2m1_pair(w32 >> 4);
            float2 w45 = unpack_e2m1_pair(w32 >> 8), w67 = unpack_e2m1_pair(w32 >> 12);
            float dp = (x0.x * w01.x + x0.y * w01.y + x0.z * w23.x + x0.w * w23.y)
                     + (x1.x * w45.x + x1.y * w45.y + x1.z * w67.x + x1.w * w67.y);
            acc += sc * dp;
        }
        if (lane < 16u) {
            bf8 xv = ap[128u + lane];
            float4 x0 = float4(xv.lo), x1 = float4(xv.hi);
            uint b16 = 64u + (lane >> 1);
            uint b32 = b16 >> 1;
            uint bh  = b16 & 1u;
            uint4  w16 = wp[b32 * 8u + r8];
            uchar2 sc2 = sp[b32 * 8u + r8];
            uint   w32 = bh ? (is_hi8 ? w16.w : w16.z) : (is_hi8 ? w16.y : w16.x);
            float  sc  = e4m3fn_fast_m8(bh ? sc2.y : sc2.x);
            float2 w01 = unpack_e2m1_pair(w32), w23 = unpack_e2m1_pair(w32 >> 4);
            float2 w45 = unpack_e2m1_pair(w32 >> 8), w67 = unpack_e2m1_pair(w32 >> 12);
            float dp = (x0.x * w01.x + x0.y * w01.y + x0.z * w23.x + x0.w * w23.y)
                     + (x1.x * w45.x + x1.y * w45.y + x1.z * w67.x + x1.w * w67.y);
            acc += sc * dp;
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float exp_out = bf16_to_f32(f32_to_bf16(acc * w2_gs[e]));
            prods[k] = exp_out * rw;
        }
    }
    if (lane == 0u) {
        // Explicit sequential sum matching MLX reduce without FMA contraction across k
        float final_acc = 0.0f;
        for (uint k = 0u; k < 8u; ++k) final_acc += prods[k];
        out[size_t(m) * 2304u + d] = f32_to_bf16(final_acc);
    }
}

// ============================================================================
// 12. Fused MXFP8 MoE Kernels (Layers 20..23)
// w13: [128, 2304, 2304] F8_E4M3 (as uint4 = 16 bytes -> 2 uint4 per 32-elem block)
//      scale: [128, 2304, 72] U8 (UE8M0 per 32 elems)
// w2:  [128, 2304, 1152] F8_E4M3, scale: [128, 2304, 36] U8 (UE8M0 per 32 elems)
// ============================================================================

inline float dot32_mxfp8(device const uchar* w32, uchar scale_u8, device const ushort* x32) {
    device const uint4* wp = (device const uint4*)w32;
    device const bf8*   xp = (device const bf8*)x32;
    uint4 w0 = wp[0];
    uint4 w1 = wp[1];
    bf8 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float acc = 0.0f;
    acc += dot(float4(unpack_e4m3_pair(w0.x), unpack_e4m3_pair(w0.x >> 8)), float4(x0.lo));
    acc += dot(float4(unpack_e4m3_pair(w0.y), unpack_e4m3_pair(w0.y >> 8)), float4(x0.hi));
    acc += dot(float4(unpack_e4m3_pair(w0.z), unpack_e4m3_pair(w0.z >> 8)), float4(x1.lo));
    acc += dot(float4(unpack_e4m3_pair(w0.w), unpack_e4m3_pair(w0.w >> 8)), float4(x1.hi));
    acc += dot(float4(unpack_e4m3_pair(w1.x), unpack_e4m3_pair(w1.x >> 8)), float4(x2.lo));
    acc += dot(float4(unpack_e4m3_pair(w1.y), unpack_e4m3_pair(w1.y >> 8)), float4(x2.hi));
    acc += dot(float4(unpack_e4m3_pair(w1.z), unpack_e4m3_pair(w1.z >> 8)), float4(x3.lo));
    acc += dot(float4(unpack_e4m3_pair(w1.w), unpack_e4m3_pair(w1.w >> 8)), float4(x3.hi));
    return acc * (ue8m0_to_f32(scale_u8) * 256.0f);
}

// Exact MLX fp_qmv_impl parity for MXFP8 M < 64 prefill:
// 32 lanes per row (values_per_thread=4, block_size=128, hardware simd_sum)!
// Grid: (1152 / 4 = 288, 8, M), TG: 128 threads (4 simdgroups -> 4 j pairs/TG)
kernel void moe_w13_swiglu_mxfp8(
    device const ushort* X       [[buffer(0)]], // [M, 2304] BF16
    device const int*    top_idx [[buffer(1)]], // [M, 8] int32
    device const uchar*  w13_q   [[buffer(2)]], // [128, 288, 72, 8] x 32B
    device const uchar*  w13_s   [[buffer(3)]], // [128, 288, 72, 8] UE8M0
    device ushort*       act_out [[buffer(4)]], // [M, 8, 1152] BF16
    uint3 tgid [[threadgroup_position_in_grid]], // x = j_grp (0..287), y = k (0..7), z = m
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint j = tgid.x * 4u + sg;
    uint k = tgid.y;
    uint m = tgid.z;
    int  e = top_idx[size_t(m) * 8u + k];

    uint row_g   = 2u * j;
    uint row_blk = row_g >> 3;
    uint r8_g    = row_g & 7u;
    uint r8_u    = r8_g + 1u;
    size_t tile_off = (size_t(e) * 288u + row_blk) * 72u * 8u;
    device const uint*  wp = (device const uint*)(w13_q + tile_off * 32u);
    device const uchar* sp = w13_s + tile_off;
    device const bfloat4* xp = (device const bfloat4*)(X + size_t(m) * 2304u);

    uint w_in_blk = lane & 7u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint iter = 0u; iter < 18u; ++iter) {
        float4 xf = float4(xp[iter * 32u + lane]);
        uint b32 = iter * 4u + (lane >> 3);

        uint  wg  = wp[(b32 * 8u + r8_g) * 8u + w_in_blk];
        float scg = ue8m0_to_f32(sp[b32 * 8u + r8_g]) * 256.0f;
        acc_g += scg * dot(float4(unpack_e4m3_pair(wg), unpack_e4m3_pair(wg >> 8)), xf);

        uint  wu  = wp[(b32 * 8u + r8_u) * 8u + w_in_blk];
        float scu = ue8m0_to_f32(sp[b32 * 8u + r8_u]) * 256.0f;
        acc_u += scu * dot(float4(unpack_e4m3_pair(wu), unpack_e4m3_pair(wu >> 8)), xf);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);

    if (lane == 0u) {
        float g = bf16_to_f32(f32_to_bf16(acc_g));
        float u = bf16_to_f32(f32_to_bf16(acc_u));
        float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
        float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
        act_out[(size_t(m) * 8u + k) * 1152u + j] = f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap);
    }
}

// Grid: (2304 / 4 = 576, M, 1), TG: 128 threads (4 simdgroups -> 4 rows/TG, 32 lanes/row!)
kernel void moe_w2_reduce_mxfp8(
    device const ushort* act_in  [[buffer(0)]], // [M, 8, 1152] BF16
    device const int*    top_idx [[buffer(1)]], // [M, 8] int32
    device const float*  top_w   [[buffer(2)]], // [M, 8] FP32
    device const uchar*  w2_q    [[buffer(3)]], // [128, 288, 36, 8] x 32B
    device const uchar*  w2_s    [[buffer(4)]], // [128, 288, 36, 8] UE8M0
    device ushort*       out     [[buffer(5)]], // [M, 2304] BF16
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint d = tgid.x * 4u + sg;
    uint m = tgid.y;
    uint row_blk = d >> 3;
    uint r8      = d & 7u;
    uint w_in_blk = lane & 7u;

    float final_acc = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        int e = top_idx[size_t(m) * 8u + k];
        float rw = top_w[size_t(m) * 8u + k];
        size_t tile_off = (size_t(e) * 288u + row_blk) * 36u * 8u;
        device const uint*    wp = (device const uint*)(w2_q + tile_off * 32u);
        device const uchar*   sp = w2_s + tile_off;
        device const bfloat4* ap = (device const bfloat4*)(act_in + (size_t(m) * 8u + k) * 1152u);

        float acc = 0.0f;
        for (uint iter = 0u; iter < 9u; ++iter) {
            float4 xf = float4(ap[iter * 32u + lane]);
            uint b32 = iter * 4u + (lane >> 3);
            uint  w32 = wp[(b32 * 8u + r8) * 8u + w_in_blk];
            float sc  = ue8m0_to_f32(sp[b32 * 8u + r8]) * 256.0f;
            acc += sc * dot(float4(unpack_e4m3_pair(w32), unpack_e4m3_pair(w32 >> 8)), xf);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float exp_out = bf16_to_f32(f32_to_bf16(acc));
            final_acc += exp_out * rw;
        }
    }
    if (lane == 0u) {
        out[size_t(m) * 2304u + d] = f32_to_bf16(final_acc);
    }
}
#pragma clang fp contract(on)

// ============================================================================
// 13. Fused LM Head (M=1 BF16 GEMV + Softcap 30.0 + Partial Argmax!)
// Saves reading/writing 800 KB logits buffer during greedy decode!
// ============================================================================

struct LmHeadParams {
    uint V;       // 200058
    uint K;       // 2304
    float softcap; // 30.0f
    uint write_logits; // 1 to also write FP32 logits[V], 0 for decode argmax only
};

kernel void lm_head_softcap_argmax_m1(
    device const ushort* X        [[buffer(0)]], // [2304] BF16
    device const ushort* W        [[buffer(1)]], // [200058, 2304] BF16
    device float*        logits   [[buffer(2)]], // [200058] FP32 (optional)
    device float*        part_val [[buffer(3)]], // [num_tgs] FP32
    device int*          part_idx [[buffer(4)]], // [num_tgs] int32
    constant LmHeadParams& p      [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    // 4 simdgroups/TG, 2 rows/sg = 8 rows/TG -> ~25008 TGs across 60 cores (half reg pressure -> peak BW!)
    uint base_row = (tg_id * 4 + sg) * 2;
    uint k8 = p.K >> 3;
    device const bf8* xv = (device const bf8*)X;

    float acc0 = 0.0f, acc1 = 0.0f;
    bool ok0 = base_row + 0 < p.V;
    bool ok1 = base_row + 1 < p.V;

    device const bf8* w0 = ok0 ? (device const bf8*)(W + size_t(base_row + 0) * p.K) : nullptr;
    device const bf8* w1 = ok1 ? (device const bf8*)(W + size_t(base_row + 1) * p.K) : nullptr;

    for (uint i = lane; i < k8; i += 32) {
        bf8 xb = xv[i];
        float4 xlo = float4(xb.lo);
        float4 xhi = float4(xb.hi);
        if (ok0) { bf8 wb = w0[i]; acc0 += dot(xlo, float4(wb.lo)) + dot(xhi, float4(wb.hi)); }
        if (ok1) { bf8 wb = w1[i]; acc1 += dot(xlo, float4(wb.lo)) + dot(xhi, float4(wb.hi)); }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    threadgroup float sg_max_v[4];
    threadgroup int   sg_max_i[4];

    if (lane == 0) {
        float inv_cap = 1.0f / p.softcap;
        float v0 = ok0 ? (metal::precise::tanh(bf16_to_f32(f32_to_bf16(acc0)) * inv_cap) * p.softcap) : -INFINITY;
        float v1 = ok1 ? (metal::precise::tanh(bf16_to_f32(f32_to_bf16(acc1)) * inv_cap) * p.softcap) : -INFINITY;
        if (p.write_logits) {
            if (ok0) logits[base_row + 0] = v0;
            if (ok1) logits[base_row + 1] = v1;
        }
        sg_max_v[sg] = (v1 > v0) ? v1 : v0;
        sg_max_i[sg] = (v1 > v0) ? int(base_row + 1) : int(base_row);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = sg_max_v[0]; int bi = sg_max_i[0];
        for (uint s = 1; s < 4; ++s) {
            if (sg_max_v[s] > bv) { bv = sg_max_v[s]; bi = sg_max_i[s]; }
        }
        part_val[tg_id] = bv;
        part_idx[tg_id] = bi;
    }
}

kernel void argmax_final_reduce(
    device const float* part_val [[buffer(0)]],
    device const int*   part_idx [[buffer(1)]],
    device int*         out_tok  [[buffer(2)]],
    constant uint&      N        [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    float bv = -INFINITY;
    int   bi = 0;
    for (uint i = tid; i < N; i += 256) {
        float v = part_val[i];
        if (v > bv) { bv = v; bi = part_idx[i]; }
    }
    // Warp reduce
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int   oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mv = sv[0]; int mi = si[0];
        for (uint s = 1; s < 8; ++s) {
            if (sv[s] > mv || (sv[s] == mv && si[s] < mi)) { mv = sv[s]; mi = si[s]; }
        }
        out_tok[0] = mi;
    }
}

// ============================================================================
// 14. Tiny Helper: Slice/Copy helper for fused QKVRSink output extraction
// ============================================================================

// Unpacks [M, N_total] -> sub-slices (or directly used with row offsets when M=1!)
kernel void extract_submatrix_bf16(
    device const ushort* src [[buffer(0)]],
    device ushort*       dst [[buffer(1)]],
    constant uint&       M   [[buffer(2)]],
    constant uint&       src_stride [[buffer(3)]],
    constant uint&       src_col_off [[buffer(4)]],
    constant uint&       dst_cols [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < dst_cols && gid.y < M) {
        dst[size_t(gid.y) * dst_cols + gid.x] = src[size_t(gid.y) * src_stride + src_col_off + gid.x];
    }
}

kernel void extract_submatrix_bf16_to_f32(
    device const ushort* src [[buffer(0)]],
    device float*        dst [[buffer(1)]],
    constant uint&       M   [[buffer(2)]],
    constant uint&       src_stride [[buffer(3)]],
    constant uint&       src_col_off [[buffer(4)]],
    constant uint&       dst_cols [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < dst_cols && gid.y < M) {
        dst[size_t(gid.y) * dst_cols + gid.x] = bf16_to_f32(src[size_t(gid.y) * src_stride + src_col_off + gid.x]);
    }
}

// ============================================================================
// 15. SPRINT 2 SUPER-FUSED KERNELS (UltraFusion Dispatch Compression!)
// ============================================================================

struct SuperEntryParams {
    uint K;                  // num_blocks (0..4; 0 for L0)
    uint Q;                  // 1 (sliding/mlp/final) or 3 (full attn)
    uint D;                  // 2304
    uint block_stride_rows;  // max_chunk
    uint save_block;         // 1 if block_boundary -> save unweighted_norm into blocks[K]
    float scale;             // 1/48
    float eps;               // 1e-6
};

// Fuses unweighted_rmsnorm(buf_h) + depth_attention(blocks, h_norm, attn_res_q) + 1..3x rmsnorm -> BF16!
// Replaces 3..5 serial dispatches with ONE SINGLE DISPATCH! Works for M >= 1.
kernel void super_attn_entry_nomessage(
    device const ushort* h_in      [[buffer(0)]], // [M, 2304] BF16
    device float*        blocks    [[buffer(1)]], // [4, max_chunk, 2304] FP32
    device const float*  queries   [[buffer(2)]], // [Q, 2304] FP32 (dummy if K==0)
    device const ushort* w_norm0   [[buffer(3)]], // [2304] BF16
    device const ushort* w_norm1   [[buffer(4)]], // [2304] BF16 (used when Q==3)
    device const ushort* w_norm2   [[buffer(5)]], // [2304] BF16 (used when Q==3)
    device ushort*       out0      [[buffer(6)]], // [M, 2304] BF16
    device ushort*       out1      [[buffer(7)]], // [M, 2304] BF16 (used when Q==3)
    device ushort*       out2      [[buffer(8)]], // [M, 2304] BF16 (used when Q==3)
    constant SuperEntryParams& p   [[buffer(9)]],
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float h_norm[2304];
    threadgroup float sbuf[16][8]; // up to 15 (N<=5, Q<=3) x 8 simdgroups

    uint d4 = p.D >> 2; // 576
    device const ushort4* h4 = (device const ushort4*)(h_in + size_t(m) * p.D);
    threadgroup float4* hn4  = (threadgroup float4*)h_norm;

    // 1) Unweighted RMSNorm of h_in -> TG h_norm[2304]
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = h4[i];
        float4 v = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w));
        hn4[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < tg_sz / 32; ++s) t += sbuf[0][s];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, float(p.D)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = sbuf[0][0];

    device float4* blk_save4 = p.save_block
        ? (device float4*)(blocks + (size_t(p.K) * p.block_stride_rows + m) * p.D)
        : nullptr;

    if (p.K == 0) {
        // Layer 0 special case: no depth_attention, just save block[0] & rmsnorm_bf16_to_bf16!
        device const ushort4* w0_4 = (device const ushort4*)w_norm0;
        device ushort4* o0_4 = (device ushort4*)(out0 + size_t(m) * p.D);
        for (uint i = tid; i < d4; i += tg_sz) {
            float4 v = hn4[i] * inv_h;
            if (p.save_block) blk_save4[i] = v;
            // Match rmsnorm_bf16_to_bf16 (round x*inv to bf16 before * w)
            float4 vn = float4(
                bf16_to_f32(f32_to_bf16(v.x)),
                bf16_to_f32(f32_to_bf16(v.y)),
                bf16_to_f32(f32_to_bf16(v.z)),
                bf16_to_f32(f32_to_bf16(v.w))
            );
            ushort4 wb = w0_4[i];
            o0_4[i] = ushort4(
                f32_to_bf16(vn.x * bf16_to_f32(wb.x)),
                f32_to_bf16(vn.y * bf16_to_f32(wb.y)),
                f32_to_bf16(vn.z * bf16_to_f32(wb.z)),
                f32_to_bf16(vn.w * bf16_to_f32(wb.w))
            );
        }
        return;
    }

    // Store normalized h_norm in TG memory & optionally save to block_states[K]
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 v = hn4[i] * inv_h;
        hn4[i] = v;
        if (p.save_block) blk_save4[i] = v;
    }

    // 2) Depth Attention over blocks[0..K-1] + h_norm with queries[Q, 2304]
    uint K = p.K;
    uint N = K + 1;
    uint Q = p.Q;
    float acc[15];
    for (uint idx = 0; idx < N * Q; ++idx) acc[idx] = 0.0f;

    for (uint i = tid; i < d4; i += tg_sz) {
        float4 x4[5];
        for (uint b = 0; b < K; ++b) {
            x4[b] = ((device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * p.D))[i];
        }
        x4[K] = hn4[i];
        for (uint j = 0; j < Q; ++j) {
            float4 q4 = ((device const float4*)(queries + size_t(j) * p.D))[i];
            for (uint b = 0; b < N; ++b) {
                acc[b * Q + j] += dot(x4[b], q4);
            }
        }
    }
    for (uint idx = 0; idx < N * Q; ++idx) {
        float v = simd_sum(acc[idx]);
        if (lane == 0) sbuf[idx][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[15];
    uint nsg = tg_sz / 32;
    for (uint idx = 0; idx < N * Q; ++idx) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[idx][s];
        w[idx] = t * p.scale;
    }
    for (uint j = 0; j < Q; ++j) {
        float mx = -INFINITY;
        for (uint b = 0; b < N; ++b) mx = max(mx, w[b * Q + j]);
        float z = 0.0f;
        for (uint b = 0; b < N; ++b) {
            w[b * Q + j] = metal::exp(w[b * Q + j] - mx);
            z += w[b * Q + j];
        }
        for (uint b = 0; b < N; ++b) w[b * Q + j] /= z;
    }

    // 3) Weighted combine + RMSNorm -> BF16 for each j in 0..Q-1 (zero DRAM roundtrip!)
    for (uint j = 0; j < Q; ++j) {
        float4 y_reg[3]; // 576 / 256 <= 3 float4s per thread!
        float ss_j = 0.0f;
        uint ridx = 0;
        for (uint i = tid; i < d4; i += tg_sz) {
            float4 o = w[K * Q + j] * hn4[i];
            for (uint b = 0; b < K; ++b) {
                float4 bv = ((device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * p.D))[i];
                o += w[b * Q + j] * bv;
            }
            y_reg[ridx++] = o;
            ss_j += dot(o, o);
        }
        ss_j = simd_sum(ss_j);
        if (lane == 0) sbuf[0][sg] = ss_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            for (uint s = 0; s < nsg; ++s) t += sbuf[0][s];
            sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, float(p.D)) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_j = sbuf[0][0];

        device const ushort4* w4 = (device const ushort4*)(j == 0 ? w_norm0 : (j == 1 ? w_norm1 : w_norm2));
        device ushort4* o4 = (device ushort4*)((j == 0 ? out0 : (j == 1 ? out1 : out2)) + size_t(m) * p.D);
        ridx = 0;
        for (uint i = tid; i < d4; i += tg_sz) {
            float4 v = y_reg[ridx++] * inv_j;
            ushort4 wb = w4[i];
            o4[i] = ushort4(
                f32_to_bf16(v.x * bf16_to_f32(wb.x)),
                f32_to_bf16(v.y * bf16_to_f32(wb.y)),
                f32_to_bf16(v.z * bf16_to_f32(wb.z)),
                f32_to_bf16(v.w * bf16_to_f32(wb.w))
            );
        }
        if (j + 1 < Q) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fuses unweighted_rmsnorm(res_f32) + depth_attention(blocks, res_norm, mlp_res_q) + rmsnorm -> BF16!
// Also used for visit-48 Final Norm (pass bf16_input=1 for final norm from buf_h[M-1])!
kernel void super_mlp_entry_nomessage(
    device const float*  res_f32   [[buffer(0)]], // [M, 2304] FP32 (or dummy if use_bf16_in)
    device const ushort* h_bf16    [[buffer(1)]], // [M, 2304] BF16 (used when save_block==2 i.e. final norm!)
    device const float*  blocks    [[buffer(2)]], // [4, max_chunk, 2304] FP32
    device const float*  query     [[buffer(3)]], // [2304] FP32
    device const ushort* w_norm    [[buffer(4)]], // [2304] BF16
    device ushort*       out       [[buffer(5)]], // [M, 2304] BF16
    constant SuperEntryParams& p   [[buffer(6)]], // save_block==2 means read h_bf16 instead of res_f32
    uint m     [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float h_norm[2304];
    threadgroup float sbuf[8][8];

    uint d4 = p.D >> 2;
    threadgroup float4* hn4 = (threadgroup float4*)h_norm;

    float ss = 0.0f;
    if (p.save_block == 2) {
        device const ushort4* h4 = (device const ushort4*)(h_bf16 + size_t(m) * p.D);
        for (uint i = tid; i < d4; i += tg_sz) {
            ushort4 xb = h4[i];
            float4 v = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w));
            hn4[i] = v;
            ss += dot(v, v);
        }
    } else {
        device const float4* r4 = (device const float4*)(res_f32 + size_t(m) * p.D);
        for (uint i = tid; i < d4; i += tg_sz) {
            float4 v = r4[i];
            hn4[i] = v;
            ss += dot(v, v);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tg_sz / 32;
    if (tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[0][s];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, float(p.D)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = sbuf[0][0];

    uint K = p.K;
    uint N = K + 1;
    float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    device const float4* q4p = (device const float4*)query;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 nr = hn4[i] * inv_r;
        hn4[i] = nr;
        float4 qv = q4p[i];
        for (uint b = 0; b < K; ++b) {
            float4 bv = ((device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * p.D))[i];
            acc[b] += dot(bv, qv);
        }
        acc[K] += dot(nr, qv);
    }
    for (uint b = 0; b < N; ++b) {
        float v = simd_sum(acc[b]);
        if (lane == 0) sbuf[b][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[5];
    float mx = -INFINITY;
    for (uint b = 0; b < N; ++b) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[b][s];
        w[b] = t * p.scale;
        mx = max(mx, w[b]);
    }
    float z = 0.0f;
    for (uint b = 0; b < N; ++b) {
        w[b] = metal::exp(w[b] - mx);
        z += w[b];
    }
    for (uint b = 0; b < N; ++b) w[b] /= z;

    float4 y_reg[3];
    float ss_y = 0.0f;
    uint ridx = 0;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 o = w[K] * hn4[i];
        for (uint b = 0; b < K; ++b) {
            float4 bv = ((device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * p.D))[i];
            o += w[b] * bv;
        }
        y_reg[ridx++] = o;
        ss_y += dot(o, o);
    }
    ss_y = simd_sum(ss_y);
    if (lane == 0) sbuf[0][sg] = ss_y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[0][s];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, float(p.D)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_y = sbuf[0][0];

    device const ushort4* w4 = (device const ushort4*)w_norm;
    device ushort4* o4 = (device ushort4*)(out + size_t(m) * p.D);
    ridx = 0;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 v = y_reg[ridx++] * inv_y;
        ushort4 wb = w4[i];
        o4[i] = ushort4(
            f32_to_bf16(v.x * bf16_to_f32(wb.x)),
            f32_to_bf16(v.y * bf16_to_f32(wb.y)),
            f32_to_bf16(v.z * bf16_to_f32(wb.z)),
            f32_to_bf16(v.w * bf16_to_f32(wb.w))
        );
    }
}

// Fused 3-input QKV GEMV for M=1 (eliminates 2 serial dispatches on 28/48 visits!)
// N_q = 6552, N_kv = 1024 (sliding) or 1056 (full). Total N = 6552 + 2*N_kv.
struct Qkv3Params {
    uint N_q;   // 6552
    uint N_kv;  // 1024 or 1056
    uint K;     // 2304
};

kernel void bf16_gemv_qkv_3in_m1(
    device const ushort* X_q   [[buffer(0)]],
    device const ushort* X_k   [[buffer(1)]],
    device const ushort* X_v   [[buffer(2)]],
    device const ushort* W_q   [[buffer(3)]], // [6552, 2304]
    device const ushort* W_k   [[buffer(4)]], // [N_kv, 2304]
    device const ushort* W_v   [[buffer(5)]], // [N_kv, 2304]
    device ushort*       Y_out [[buffer(6)]], // [6552 + 2*N_kv]
    constant Qkv3Params& p     [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = (tg_id * 4 + sg) * 2;
    uint N_tot = p.N_q + 2 * p.N_kv;
    if (row0 >= N_tot) return;

    device const ushort* X_ptr;
    device const ushort* W_ptr;
    uint lrow;
    if (row0 < p.N_q) {
        X_ptr = X_q; W_ptr = W_q; lrow = row0;
    } else if (row0 < p.N_q + p.N_kv) {
        X_ptr = X_k; W_ptr = W_k; lrow = row0 - p.N_q;
    } else {
        X_ptr = X_v; W_ptr = W_v; lrow = row0 - p.N_q - p.N_kv;
    }

    device const bf8* xv = (device const bf8*)X_ptr;
    device const bf8* w0 = (device const bf8*)(W_ptr + size_t(lrow) * p.K);
    device const bf8* w1 = (device const bf8*)(W_ptr + size_t(lrow + 1) * p.K);

    uint k8 = p.K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < k8; i += 32) {
        bf8 xb = xv[i];
        float4 xlo = float4(xb.lo);
        float4 xhi = float4(xb.hi);
        bf8 wb0 = w0[i];
        bf8 wb1 = w1[i];
        acc0 += dot(xlo, float4(wb0.lo)) + dot(xhi, float4(wb0.hi));
        acc1 += dot(xlo, float4(wb1.lo)) + dot(xhi, float4(wb1.hi));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y_out[row0]     = f32_to_bf16(acc0);
        Y_out[row0 + 1] = f32_to_bf16(acc1);
    }
}

// Super-fused K_sconv + V_sconv + Q_rel_prep in ONE 40-TG launch for M=1!
// Grid: (40, 1, 1), TG: 128 threads.
// tgid in 0..7: K sconv + L2 clip -> k_cache
// tgid in 8..15: V sconv + RMSNorm -> v_cache
// tgid in 16..39: Q L2 clip + Rel L2 clip + tau + Rel proj -> q_ready & rel_bias
struct SuperKvQRelParams {
    uint pos;
    uint kv_cap;
    uint is_full;     // 0=sliding (static sconv, ring), 1=full (dynamic sconv, linear, tau)
    uint n_kv_stride; // 1024 (sliding) or 1056 (full) inside qkv_buf
    float qk_thresh;
    float rel_thresh;
    float log_floor;
    float log_alpha;
    float eps;
};

kernel void super_kv_sconv_q_rel_m1(
    device const ushort* qkv_buf    [[buffer(0)]], // [0..3071]=Q, [3072..3455]=R, [6552..]=K(+kdyn), V(+vdyn)
    device const ushort* k_sconv_w  [[buffer(1)]],
    device const ushort* v_sconv_w  [[buffer(2)]],
    device ushort*       conv_k     [[buffer(3)]], // [3, 1024]
    device ushort*       conv_v     [[buffer(4)]], // [3, 1024]
    device ushort*       k_cache    [[buffer(5)]], // [8, kv_cap, 128]
    device ushort*       v_cache    [[buffer(6)]], // [8, kv_cap, 128]
    device const ushort* q_scale    [[buffer(7)]], // [24, 128]
    device const ushort* r_scale    [[buffer(8)]], // [24, 16]
    device const ushort* rel_proj   [[buffer(9)]], // [16, 1024]
    device ushort*       q_out      [[buffer(10)]], // [24, 128]
    device ushort*       rel_out    [[buffer(11)]], // [24, 1024]
    constant SuperKvQRelParams& p   [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]], // 0..127
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float buf[4];

    if (tgid < 16) {
        bool is_key = (tgid < 8);
        uint h = is_key ? tgid : (tgid - 8);
        uint c = h * 128 + tid;
        device const ushort* raw_in = qkv_buf + 6552 + (is_key ? 0 : p.n_kv_stride);
        device const ushort* cw     = is_key ? k_sconv_w : v_sconv_w;
        device ushort*       cstate = is_key ? conv_k : conv_v;
        device ushort*       cache  = is_key ? k_cache : v_cache;

        float x  = bf16_to_f32(raw_in[c]);
        float s0 = bf16_to_f32(cstate[0 * 1024 + c]); // t-3
        float s1 = bf16_to_f32(cstate[1 * 1024 + c]); // t-2
        float s2 = bf16_to_f32(cstate[2 * 1024 + c]); // t-1

        float v;
        if (!p.is_full) {
            constexpr float sqrt5 = 2.2360679774997898f;
            float cv = bf16_to_f32(f32_to_bf16(
                bf16_to_f32(cw[c * 4 + 0]) * s0 +
                bf16_to_f32(cw[c * 4 + 1]) * s1 +
                bf16_to_f32(cw[c * 4 + 2]) * s2 +
                bf16_to_f32(cw[c * 4 + 3]) * x
            ));
            v = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
        } else {
            device const ushort* dw = raw_in + 1024 + h * 4;
            float cv = (bf16_to_f32(cw[0 * 1024 + c]) + bf16_to_f32(dw[0])) * x
                     + (bf16_to_f32(cw[1 * 1024 + c]) + bf16_to_f32(dw[1])) * s2
                     + (bf16_to_f32(cw[2 * 1024 + c]) + bf16_to_f32(dw[2])) * s1
                     + (bf16_to_f32(cw[3 * 1024 + c]) + bf16_to_f32(dw[3])) * s0;
            v = bf16_to_f32(f32_to_bf16((cv + x) * (1.0f / 3.0f)));
        }

        cstate[0 * 1024 + c] = f32_to_bf16(s1);
        cstate[1 * 1024 + c] = f32_to_bf16(s2);
        cstate[2 * 1024 + c] = f32_to_bf16(x);

        float sq = simd_sum(v * v);
        if (lane == 0) buf[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = buf[0] + buf[1] + buf[2] + buf[3];

        float normed;
        if (is_key) {
            float nrm = metal::precise::sqrt(tot);
            normed = v * min(metal::precise::divide(p.qk_thresh, nrm + 1e-6f), 1.0f);
        } else {
            normed = v * metal::precise::rsqrt(tot * (1.0f / 128.0f) + p.eps);
        }
        uint slot = p.is_full ? p.pos : (p.pos & (p.kv_cap - 1));
        cache[(size_t(h) * p.kv_cap + slot) * 128 + tid] = f32_to_bf16(normed);
        return;
    }

    // tgid in 16..39: Q & Rel prep for head h = tgid - 16
    uint h = tgid - 16;
    float tau = 1.0f;
    if (p.is_full) {
        tau = compute_tau_nofma(p.pos, p.log_floor, p.log_alpha);
    }

    uint qidx = h * 128 + tid;
    float qv = bf16_to_f32(qkv_buf[qidx]) * bf16_to_f32(q_scale[qidx]);
    float qsq = simd_sum(qv * qv);
    if (lane == 0) buf[sg] = qsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qnorm = metal::precise::sqrt(buf[0] + buf[1] + buf[2] + buf[3]);
    float qclip = qv * min(p.qk_thresh / (qnorm + 1e-6f), 1.0f);
    if (p.is_full) qclip = bf16_to_f32(f32_to_bf16(qclip)) * tau;
    q_out[qidx] = f32_to_bf16(qclip);

    threadgroup float rel_s[16];
    if (tid < 16) {
        uint ridx = h * 16 + tid;
        float rv = bf16_to_f32(qkv_buf[3072 + ridx]) * bf16_to_f32(r_scale[ridx]);
        float rsq = rv * rv;
        rsq += simd_shuffle_xor(rsq, 1);
        rsq += simd_shuffle_xor(rsq, 2);
        rsq += simd_shuffle_xor(rsq, 4);
        rsq += simd_shuffle_xor(rsq, 8);
        float rclip = rv * min(p.rel_thresh / (metal::precise::sqrt(rsq) + 1e-6f), 1.0f);
        rclip = bf16_to_f32(f32_to_bf16(rclip));
        if (p.is_full) rclip = bf16_to_f32(f32_to_bf16(rclip * tau));
        rel_s[tid] = rclip;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Vectorized coalesced 128-bit bf8 rel_proj (128 threads x 8 cols = 1024 cols EXACT! Outer loop r=0..15!)
    if (tid * 8 <= p.pos) {
        device const bf8* rp8 = (device const bf8*)rel_proj;
        float4 alo = float4(0.0f);
        float4 ahi = float4(0.0f);
        for (uint r = 0; r < 16; ++r) {
            float rs = rel_s[r];
            bf8 w = rp8[r * 128 + tid];
            alo += rs * float4(w.lo);
            ahi += rs * float4(w.hi);
        }
        bf8 res;
        res.lo = bfloat4(alo);
        res.hi = bfloat4(ahi);
        ((device bf8*)(rel_out + size_t(h) * 1024))[tid] = res;
    }
}

// Fused O-proj GEMV + Post-Attention SConv + Residual Add -> buf_res_f32 (M=1)!
// Eliminates 48 post_sconv dispatches + 48 DRAM roundtrips of buf_o_out!
struct OProjSconvParams {
    uint N;                // 2304
    uint K;                // 3072
    uint add_residual_bf16; // 1 if !block_boundary, 0 if block_boundary
};

kernel void bf16_gemv_m1_post_sconv(
    device const ushort* X          [[buffer(0)]], // [3072] BF16
    device const ushort* W          [[buffer(1)]], // [2304, 3072] BF16
    device const ushort* conv_w     [[buffer(2)]], // [2304, 4] BF16
    device ushort*       conv_state [[buffer(3)]], // [3, 2304] BF16
    device const ushort* res_bf16   [[buffer(4)]], // [2304] BF16 (buf_h)
    device float*        out_f32    [[buffer(5)]], // [2304] FP32 (buf_res_f32)
    constant OProjSconvParams& p    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = (tg_id * 4 + sg) * 2;
    if (row0 >= p.N) return;

    device const bf8* w0 = (device const bf8*)(W + size_t(row0) * p.K);
    device const bf8* w1 = (device const bf8*)(W + size_t(row0 + 1) * p.K);
    device const bf8* xv = (device const bf8*)X;

    uint k8 = p.K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < k8; i += 32) {
        bf8 xb = xv[i];
        float4 xlo = float4(xb.lo);
        float4 xhi = float4(xb.hi);
        bf8 wb0 = w0[i];
        bf8 wb1 = w1[i];
        acc0 += dot(xlo, float4(wb0.lo)) + dot(xhi, float4(wb0.hi));
        acc1 += dot(xlo, float4(wb1.lo)) + dot(xhi, float4(wb1.hi));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    if (lane == 0) {
        constexpr float sqrt5 = 2.2360679774997898f;
        float accs[2] = {acc0, acc1};
        for (uint r = 0; r < 2; ++r) {
            uint d = row0 + r;
            float x = bf16_to_f32(f32_to_bf16(accs[r]));
            ushort4 cw = *(device const ushort4*)(conv_w + d * 4);
            float s0 = bf16_to_f32(conv_state[0 * p.N + d]);
            float s1 = bf16_to_f32(conv_state[1 * p.N + d]);
            float s2 = bf16_to_f32(conv_state[2 * p.N + d]);
            float cv = bf16_to_f32(f32_to_bf16(
                bf16_to_f32(cw.x) * s0 + bf16_to_f32(cw.y) * s1 + bf16_to_f32(cw.z) * s2 + bf16_to_f32(cw.w) * x
            ));
            float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
            conv_state[0 * p.N + d] = f32_to_bf16(s1);
            conv_state[1 * p.N + d] = f32_to_bf16(s2);
            conv_state[2 * p.N + d] = f32_to_bf16(x);
            if (p.add_residual_bf16) out_val += bf16_to_f32(res_bf16[d]);
            out_f32[d] = out_val;
        }
    }
}

// Helper: 32-lane warp Top-8 router selection (exact match to MLX expert_routing!)
inline void select_top8_warp(
    device const float* logits,
    device const float* bias,
    float route_scale,
    uint lane,
    threadgroup int* out_idx,
    threadgroup float* out_w
) {
    float score[4];
    float biased[4];
    for (int i = 0; i < 4; ++i) {
        int e = int(lane) + 32 * i;
        float x = logits[e];
        float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        score[i] = (x < 0.0f) ? y : (1.0f - y);
        biased[i] = score[i] + bias[e];
    }
    float w[8];
    for (int k = 0; k < 8; ++k) {
        float best = -INFINITY;
        int best_e = 128;
        for (int i = 0; i < 4; ++i) {
            int e = int(lane) + 32 * i;
            if (biased[i] > best || (biased[i] == best && e < best_e)) {
                best = biased[i];
                best_e = e;
            }
        }
        float top = simd_max(best);
        int winner = simd_min(best == top ? best_e : 128);
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) {
            if (int(lane) + 32 * i == winner) {
                s = score[i];
                biased[i] = -INFINITY;
            }
        }
        w[k] = simd_sum(s);
        if (lane == 0) out_idx[k] = winner;
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int k = 0; k < 8; ++k) total += w[k];
        float inv = route_scale / (total + 1e-20f);
        for (int k = 0; k < 8; ++k) out_w[k] = w[k] * inv;
    }
}

// Fused Top-8 Router Select + NVFP4 w13 SwiGLU for M=1 (eliminates moe_router_select_top8 dispatch!)
kernel void moe_w13_nvfp4_fused_top8(
    device const ushort* X          [[buffer(0)]], // [2304] BF16
    device const float*  r_logits   [[buffer(1)]], // [128] FP32
    device const float*  r_bias     [[buffer(2)]], // [128] FP32
    device int*          g_top_idx  [[buffer(3)]], // [8] int32 (written by TG (0,0) for w2!)
    device float*        g_top_w    [[buffer(4)]], // [8] FP32
    device const uint2*  w13_q      [[buffer(5)]],
    device const uchar*  w13_s      [[buffer(6)]],
    device const float*  w13_gs     [[buffer(7)]],
    device ushort*       act_out    [[buffer(8)]], // [8, 1152] BF16
    constant float&      route_scale [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x=0..287, y=0..7
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int   s_idx[8];
    threadgroup float s_w[8];
    if (sg == 0) {
        select_top8_warp(r_logits, r_bias, route_scale, lane, s_idx, s_w);
        if (tgid.x == 0 && tgid.y == 0 && lane < 8) {
            // Note: lane==0 wrote s_idx/s_w; barrier below before lane<8 or just write in lane==0!
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgid.x == 0 && tgid.y == 0 && sg == 0 && lane < 8) {
        g_top_idx[lane] = s_idx[lane];
        g_top_w[lane]   = s_w[lane];
    }

    uint j = tgid.x * 4 + sg;
    uint k = tgid.y;
    int e = s_idx[k];

    uint is_up = lane >> 4;
    uint slane = lane & 15u;
    uint row = 2 * j + is_up;

    size_t row_off = (size_t(e) * 2304 + row) * 144;
    device const uint2* wp = w13_q + row_off;
    device const uchar* sp = w13_s + row_off;

    float acc = 0.0f;
    for (uint b = slane; b < 144; b += 16) {
        acc += dot16_nvfp4(wp[b], sp[b], X + b * 16);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    float up_val = simd_shuffle(acc, 16);
    if (lane == 0) {
        float gs = w13_gs[e];
        float g = bf16_to_f32(f32_to_bf16(acc * gs));
        float u = bf16_to_f32(f32_to_bf16(up_val * gs));
        float g_cap = metal::precise::tanh(g / 4.0f) * 4.0f;
        float u_cap = metal::precise::tanh(u / 25.0f) * 25.0f;
        act_out[size_t(k) * 1152 + j] = f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap);
    }
}

// Fused Top-8 Router Select + MXFP8 w13 SwiGLU for M=1
kernel void moe_w13_mxfp8_fused_top8(
    device const ushort* X          [[buffer(0)]],
    device const float*  r_logits   [[buffer(1)]],
    device const float*  r_bias     [[buffer(2)]],
    device int*          g_top_idx  [[buffer(3)]],
    device float*        g_top_w    [[buffer(4)]],
    device const uchar*  w13_q      [[buffer(5)]],
    device const uchar*  w13_s      [[buffer(6)]],
    device ushort*       act_out    [[buffer(7)]],
    constant float&      route_scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x=0..143, y=0..7
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int   s_idx[8];
    threadgroup float s_w[8];
    if (sg == 0) {
        select_top8_warp(r_logits, r_bias, route_scale, lane, s_idx, s_w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgid.x == 0 && tgid.y == 0 && sg == 0 && lane < 8) {
        g_top_idx[lane] = s_idx[lane];
        g_top_w[lane]   = s_w[lane];
    }

    uint pair_in_sg = lane >> 4;
    uint is_up      = (lane >> 3) & 1u;
    uint slane      = lane & 7u;
    uint j          = (tgid.x * 4 + sg) * 2 + pair_in_sg;
    uint k          = tgid.y;
    int e           = s_idx[k];
    uint row        = 2 * j + is_up;

    device const uchar* wp = w13_q + (size_t(e) * 2304 + row) * 2304;
    device const uchar* sp = w13_s + (size_t(e) * 2304 + row) * 72;

    float acc = 0.0f;
    for (uint b = slane; b < 72; b += 8) {
        acc += dot32_mxfp8(wp + b * 32, sp[b], X + b * 32);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    float up_val = simd_shuffle_xor(acc, 8);
    if (is_up == 0 && slane == 0) {
        float g = bf16_to_f32(f32_to_bf16(acc));
        float u = bf16_to_f32(f32_to_bf16(up_val));
        float g_cap = metal::precise::tanh(g / 4.0f) * 4.0f;
        float u_cap = metal::precise::tanh(u / 25.0f) * 25.0f;
        act_out[size_t(k) * 1152 + j] = f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap);
    }
}

// Fused NVFP4 w2 + weighted reduce + post_mlp_sconv + residual_f32 -> buf_h BF16 (M=1)!
// Eliminates 40 post_sconv dispatches + DRAM roundtrips!
kernel void moe_w2_nvfp4_post_sconv(
    device const ushort* act_in     [[buffer(0)]], // [8, 1152] BF16
    device const int*    top_idx    [[buffer(1)]], // [8] int32
    device const float*  top_w      [[buffer(2)]], // [8] FP32
    device const uint2*  w2_q       [[buffer(3)]],
    device const uchar*  w2_s       [[buffer(4)]],
    device const float*  w2_gs      [[buffer(5)]],
    device const ushort* conv_w     [[buffer(6)]], // [2304, 4] BF16
    device ushort*       conv_state [[buffer(7)]], // [3, 2304] BF16
    device const float*  res_f32    [[buffer(8)]], // [2304] FP32
    device ushort*       h_out      [[buffer(9)]], // [2304] BF16
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint sub   = lane >> 3;
    uint slane = lane & 7u;
    uint d     = (tgid * 4 + sg) * 4 + sub;

    float final_acc = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        int e = top_idx[k];
        float rw = top_w[k];
        size_t row_off = (size_t(e) * 2304 + d) * 72;
        device const uint2* wp = w2_q + row_off;
        device const uchar* sp = w2_s + row_off;
        device const ushort* ap = act_in + size_t(k) * 1152;

        float acc = 0.0f;
        for (uint b = slane; b < 72; b += 8) {
            acc += dot16_nvfp4(wp[b], sp[b], ap + b * 16);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (slane == 0) {
            float exp_out = bf16_to_f32(f32_to_bf16(acc * w2_gs[e]));
            final_acc += exp_out * rw;
        }
    }
    if (slane == 0) {
        constexpr float sqrt5 = 2.2360679774997898f;
        float x = bf16_to_f32(f32_to_bf16(final_acc));
        ushort4 cw = *(device const ushort4*)(conv_w + d * 4);
        float s0 = bf16_to_f32(conv_state[0 * 2304 + d]);
        float s1 = bf16_to_f32(conv_state[1 * 2304 + d]);
        float s2 = bf16_to_f32(conv_state[2 * 2304 + d]);
        float cv = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(cw.x) * s0 + bf16_to_f32(cw.y) * s1 + bf16_to_f32(cw.z) * s2 + bf16_to_f32(cw.w) * x
        ));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5))) + res_f32[d];
        conv_state[0 * 2304 + d] = f32_to_bf16(s1);
        conv_state[1 * 2304 + d] = f32_to_bf16(s2);
        conv_state[2 * 2304 + d] = f32_to_bf16(x);
        h_out[d] = f32_to_bf16(out_val);
    }
}

// Fused MXFP8 w2 + weighted reduce + post_mlp_sconv + residual_f32 -> buf_h BF16 (M=1)!
kernel void moe_w2_mxfp8_post_sconv(
    device const ushort* act_in     [[buffer(0)]],
    device const int*    top_idx    [[buffer(1)]],
    device const float*  top_w      [[buffer(2)]],
    device const uchar*  w2_q       [[buffer(3)]],
    device const uchar*  w2_s       [[buffer(4)]],
    device const ushort* conv_w     [[buffer(5)]],
    device ushort*       conv_state [[buffer(6)]],
    device const float*  res_f32    [[buffer(7)]],
    device ushort*       h_out      [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint sub   = lane >> 3;
    uint slane = lane & 7u;
    uint d     = (tgid * 4 + sg) * 4 + sub;

    float final_acc = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        int e = top_idx[k];
        float rw = top_w[k];
        device const uchar* wp = w2_q + (size_t(e) * 2304 + d) * 1152;
        device const uchar* sp = w2_s + (size_t(e) * 2304 + d) * 36;
        device const ushort* ap = act_in + size_t(k) * 1152;

        float acc = 0.0f;
        for (uint b = slane; b < 36; b += 8) {
            acc += dot32_mxfp8(wp + b * 32, sp[b], ap + b * 32);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (slane == 0) {
            float exp_out = bf16_to_f32(f32_to_bf16(acc));
            final_acc += exp_out * rw;
        }
    }
    if (slane == 0) {
        constexpr float sqrt5 = 2.2360679774997898f;
        float x = bf16_to_f32(f32_to_bf16(final_acc));
        ushort4 cw = *(device const ushort4*)(conv_w + d * 4);
        float s0 = bf16_to_f32(conv_state[0 * 2304 + d]);
        float s1 = bf16_to_f32(conv_state[1 * 2304 + d]);
        float s2 = bf16_to_f32(conv_state[2 * 2304 + d]);
        float cv = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(cw.x) * s0 + bf16_to_f32(cw.y) * s1 + bf16_to_f32(cw.z) * s2 + bf16_to_f32(cw.w) * x
        ));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5))) + res_f32[d];
        conv_state[0 * 2304 + d] = f32_to_bf16(s1);
        conv_state[1 * 2304 + d] = f32_to_bf16(s2);
        conv_state[2 * 2304 + d] = f32_to_bf16(x);
        h_out[d] = f32_to_bf16(out_val);
    }
}

// ============================================================================
// 16. SPRINT 2 E2b: BATCHED MESSAGEGATE SUPER-FUSION + FAST ATTENTION + W13 V2
// ============================================================================

// 16a) Super-fused MessageGate Attention Entry (M=1):
// Fuses 6 dispatches into 1:
//   msg_bank depth_attn (4 queries) + unweighted_rmsnorm(buf_h) + block depth_attn (1 or 3 queries)
//   + 3x msg_gate_prep_cat -> cat_3x[3, 4608]!
// Grid: (1, 1, 1), TG: 256 threads.
kernel void super_msg_attn_entry_m1(
    device const ushort* h_in           [[buffer(0)]], // [2304] BF16
    device float*        blocks         [[buffer(1)]], // [4, max_chunk, 2304] FP32
    device const float*  attn_res_q     [[buffer(2)]], // [Q, 2304] FP32
    device const float*  msg_bank_block [[buffer(3)]], // [2304] FP32
    device const float*  msg_bank_part  [[buffer(4)]], // [2304] FP32
    device const float*  msg_q          [[buffer(5)]], // [4, 2304] FP32
    device float*        attn_in_out    [[buffer(6)]], // [Q, 2304] FP32
    device float*        messages_out   [[buffer(7)]], // [4, 2304] FP32
    device ushort*       cat_3x_out     [[buffer(8)]], // [3, 4608] BF16
    constant SuperEntryParams& p        [[buffer(9)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float h_norm[2304];
    threadgroup float sbuf[24][8]; // up to 15 (attn) + 8 (msg) = 23 dots x 8 simdgroups

    uint d4 = p.D >> 2; // 576
    uint nsg = tg_sz / 32;
    device const ushort4* h4 = (device const ushort4*)h_in;
    threadgroup float4* hn4  = (threadgroup float4*)h_norm;

    // 1) Unweighted RMSNorm of h_in -> TG h_norm[2304]
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        ushort4 xb = h4[i];
        float4 v = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w));
        hn4[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[0][s];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, float(p.D)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = sbuf[0][0];

    device float4* blk_save4 = p.save_block
        ? (device float4*)(blocks + size_t(p.K) * p.block_stride_rows * p.D)
        : nullptr;

    // 2) Simultaneously compute BOTH depth-attention dot products (attn blocks AND msg bank)!
    uint K = p.K;
    uint N = K + 1;
    uint Q = p.Q; // 1 or 3
    float att_acc[15];
    for (uint idx = 0; idx < N * Q; ++idx) att_acc[idx] = 0.0f;
    float msg_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // 2 keys x 4 queries

    device const float4* mbb4 = (device const float4*)msg_bank_block;
    device const float4* mbp4 = (device const float4*)msg_bank_part;

    for (uint i = tid; i < d4; i += tg_sz) {
        float4 hn = hn4[i] * inv_h;
        hn4[i] = hn;
        if (p.save_block) blk_save4[i] = hn;

        // Attn depth-attn dots
        float4 x4[5];
        for (uint b = 0; b < K; ++b) {
            x4[b] = ((device const float4*)(blocks + size_t(b) * p.block_stride_rows * p.D))[i];
        }
        x4[K] = hn;
        for (uint j = 0; j < Q; ++j) {
            float4 q4 = ((device const float4*)(attn_res_q + size_t(j) * p.D))[i];
            for (uint b = 0; b < N; ++b) {
                att_acc[b * Q + j] += dot(x4[b], q4);
            }
        }

        // Message bank depth-attn dots (2 keys x 4 queries)
        float4 mb0 = mbb4[i];
        float4 mb1 = mbp4[i];
        for (uint j = 0; j < 4; ++j) {
            float4 mq4 = ((device const float4*)(msg_q + size_t(j) * p.D))[i];
            msg_acc[0 * 4 + j] += dot(mb0, mq4);
            msg_acc[1 * 4 + j] += dot(mb1, mq4);
        }
    }

    for (uint idx = 0; idx < N * Q; ++idx) {
        float v = simd_sum(att_acc[idx]);
        if (lane == 0) sbuf[idx][sg] = v;
    }
    for (uint idx = 0; idx < 8; ++idx) {
        float v = simd_sum(msg_acc[idx]);
        if (lane == 0) sbuf[15 + idx][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax for attn depth-attn
    float wa[15];
    for (uint idx = 0; idx < N * Q; ++idx) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[idx][s];
        wa[idx] = t * p.scale;
    }
    for (uint j = 0; j < Q; ++j) {
        float mx = -INFINITY;
        for (uint b = 0; b < N; ++b) mx = max(mx, wa[b * Q + j]);
        float z = 0.0f;
        for (uint b = 0; b < N; ++b) {
            wa[b * Q + j] = metal::exp(wa[b * Q + j] - mx);
            z += wa[b * Q + j];
        }
        for (uint b = 0; b < N; ++b) wa[b * Q + j] /= z;
    }

    // Softmax for msg bank depth-attn (2 keys x 4 queries)
    float wm[8];
    for (uint j = 0; j < 4; ++j) {
        float t0 = 0.0f, t1 = 0.0f;
        for (uint s = 0; s < nsg; ++s) {
            t0 += sbuf[15 + 0 * 4 + j][s];
            t1 += sbuf[15 + 1 * 4 + j][s];
        }
        t0 *= p.scale; t1 *= p.scale;
        float mx = max(t0, t1);
        float e0 = metal::exp(t0 - mx);
        float e1 = metal::exp(t1 - mx);
        float invz = 1.0f / (e0 + e1);
        wm[0 * 4 + j] = e0 * invz;
        wm[1 * 4 + j] = e1 * invz;
    }

    // 3) Combine attn_in[Q] & messages[4], write them out, AND accumulate sum-of-squares for cat_3x!
    float ss_x[3] = {0.0f, 0.0f, 0.0f};
    float ss_m[3] = {0.0f, 0.0f, 0.0f};
    float4 x_reg[3][3]; // [ridx][j] (ridx <= 2 for d4=576, tg_sz=256)
    float4 m_reg[3][3]; // [ridx][g=0..2]

    uint ridx = 0;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 x4[5];
        for (uint b = 0; b < K; ++b) {
            x4[b] = ((device const float4*)(blocks + size_t(b) * p.block_stride_rows * p.D))[i];
        }
        x4[K] = hn4[i];
        for (uint j = 0; j < Q; ++j) {
            float4 o = float4(0.0f);
            for (uint b = 0; b < N; ++b) o += wa[b * Q + j] * x4[b];
            ((device float4*)(attn_in_out + size_t(j) * p.D))[i] = o;
            x_reg[ridx][j] = o;
            ss_x[j] += dot(o, o);
        }

        float4 mb0 = mbb4[i];
        float4 mb1 = mbp4[i];
        for (uint g = 0; g < 4; ++g) {
            float4 mg = wm[0 * 4 + g] * mb0 + wm[1 * 4 + g] * mb1;
            ((device float4*)(messages_out + size_t(g) * p.D))[i] = mg;
            if (g < 3) {
                m_reg[ridx][g] = mg;
                ss_m[g] += dot(mg, mg);
            }
        }
        ridx++;
    }

    for (uint j = 0; j < Q; ++j) {
        float v = simd_sum(ss_x[j]);
        if (lane == 0) sbuf[j][sg] = v;
    }
    for (uint g = 0; g < 3; ++g) {
        float v = simd_sum(ss_m[g]);
        if (lane == 0) sbuf[3 + g][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invx[3], invm[3];
    for (uint j = 0; j < Q; ++j) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[j][s];
        invx[j] = 1.0f / metal::precise::sqrt(t / float(p.D) + p.eps);
    }
    if (Q == 1) { invx[1] = invx[0]; invx[2] = invx[0]; }
    for (uint g = 0; g < 3; ++g) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[3 + g][s];
        invm[g] = 1.0f / metal::precise::sqrt(t / float(p.D) + p.eps);
    }

    // 4) Write cat_3x_out[0..2, 0..4607] directly from registers!
    ridx = 0;
    for (uint i = tid; i < d4; i += tg_sz) {
        for (uint g = 0; g < 3; ++g) {
            float4 xv = x_reg[ridx][Q == 1 ? 0 : g] * invx[g];
            float4 mv = m_reg[ridx][g] * invm[g];
            device ushort4* cdst_x = (device ushort4*)(cat_3x_out + size_t(g) * (2 * p.D));
            device ushort4* cdst_m = (device ushort4*)(cat_3x_out + size_t(g) * (2 * p.D) + p.D);
            cdst_x[i] = ushort4(f32_to_bf16(xv.x), f32_to_bf16(xv.y), f32_to_bf16(xv.z), f32_to_bf16(xv.w));
            cdst_m[i] = ushort4(f32_to_bf16(mv.x), f32_to_bf16(mv.y), f32_to_bf16(mv.z), f32_to_bf16(mv.w));
        }
        ridx++;
    }
}

// 16b) Batched 3x MessageGate down_proj GEMV (M=1): [3, 4608] @ [3, 64, 4608]^T -> [3, 64] BF16!
// Grid: (96, 1, 1), TG: 64 threads (2 simdgroups/TG, 1 simdgroup per output row -> 192 rows total!)
// Uses 128-bit bf8 loads (8 BF16/load -> 576/32 = 18 loads/lane!).
kernel void batched_msg_down_gemv_3x_m1(
    device const bf8*    cat_3x    [[buffer(0)]], // [3, 576] bf8 (4608 BF16 each)
    device const bf8*    down_w_3x [[buffer(1)]], // [3, 64, 576] bf8
    device ushort*       z_3x_out  [[buffer(2)]], // [3, 64] BF16
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint row_glob = tgid * 2 + sg; // 0..191
    uint g = row_glob >> 6;        // 0..2
    device const bf8* xp = cat_3x + size_t(g) * 576;
    device const bf8* wp = down_w_3x + size_t(row_glob) * 576;

    float acc = 0.0f;
    for (uint i = lane; i < 576; i += 32) {
        bf8 x = xp[i];
        bf8 w = wp[i];
        acc += dot(float4(x.lo), float4(w.lo)) + dot(float4(x.hi), float4(w.hi));
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        z_3x_out[row_glob] = f32_to_bf16(acc);
    }
}

// 16c) Batched 3x MessageGate Apply + Partial Sum-of-Squares (M=1)!
// Grid: (36, 3, 1) = 108 TGs, TG: 256 threads (8 simdgroups x 8 rows/sg = 64 rows/TG -> 36*64 = 2304 EXACT!)
// 4 lanes per row: each lane loads 2 bf8 (16 elems) of forget_w + 2 bf8 of gain_w!
kernel void batched_msg_apply_3x_with_ss_m1(
    device const float*  attn_in     [[buffer(0)]], // [Q, 2304] FP32
    device const float*  messages    [[buffer(1)]], // [4, 2304] FP32
    device const ushort* z_3x        [[buffer(2)]], // [3, 64] BF16
    device const bf8*    fg_w_3x     [[buffer(3)]], // [3, 2304, 16] bf8 ([0..7]=forget, [8..15]=gain)
    device float*        y_3x_out    [[buffer(4)]], // [3, 2304] FP32
    device float*        part_ss_3x  [[buffer(5)]], // [3, 36] FP32
    constant uint&       x_stride_v  [[buffer(6)]], // 1 (sliding) or 3 (full)
    uint2 tgid [[threadgroup_position_in_grid]],    // x = 0..35, y = g (0..2)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint g = tgid.y;
    threadgroup float zs[64];
    if (tid < 64) {
        zs[tid] = bf16_to_f32(z_3x[g * 64 + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub   = lane >> 2;  // 0..7 (8 rows per simdgroup)
    uint slane = lane & 3u;  // 0..3 (4 lanes per row, 16 elems/lane = 2 bf8s!)
    uint d     = tgid.x * 64 + sg * 8 + sub;

    device const bf8* wrow = fg_w_3x + (size_t(g) * 2304 + d) * 16;
    uint zoff = slane * 16;
    float4 z0 = *(threadgroup const float4*)(zs + zoff + 0);
    float4 z1 = *(threadgroup const float4*)(zs + zoff + 4);
    float4 z2 = *(threadgroup const float4*)(zs + zoff + 8);
    float4 z3 = *(threadgroup const float4*)(zs + zoff + 12);

    bf8 f0 = wrow[slane * 2 + 0];
    bf8 f1 = wrow[slane * 2 + 1];
    bf8 g0 = wrow[8 + slane * 2 + 0];
    bf8 g1 = wrow[8 + slane * 2 + 1];

    float df = dot(z0, float4(f0.lo)) + dot(z1, float4(f0.hi))
             + dot(z2, float4(f1.lo)) + dot(z3, float4(f1.hi));
    float dg = dot(z0, float4(g0.lo)) + dot(z1, float4(g0.hi))
             + dot(z2, float4(g1.lo)) + dot(z3, float4(g1.hi));

    df += simd_shuffle_xor(df, 2);
    df += simd_shuffle_xor(df, 1);
    dg += simd_shuffle_xor(dg, 2);
    dg += simd_shuffle_xor(dg, 1);

    float ysq = 0.0f;
    if (slane == 0) {
        uint x_idx = (x_stride_v == 1) ? 0 : g;
        float xv = attn_in[size_t(x_idx) * 2304 + d];
        float mv = messages[size_t(g) * 2304 + d];
        float fg = metal::precise::tanh(df);
        float mg = metal::precise::tanh(dg);
        float yv = (1.0f - fg) * xv + mg * mv;
        y_3x_out[size_t(g) * 2304 + d] = yv;
        ysq = yv * yv;
    }
    ysq = simd_sum(ysq);
    threadgroup float sg_ss[8];
    if (lane == 0) sg_ss[sg] = ysq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sg_ss[0] + sg_ss[1] + sg_ss[2] + sg_ss[3]
                  + sg_ss[4] + sg_ss[5] + sg_ss[6] + sg_ss[7];
        part_ss_3x[g * 36 + tgid.x] = tot;
    }
}

// 16d) Fused RMSNorm + 3-input QKV GEMV (M=1): ELIMINATES ALL 3x24 = 72 QKV rmsnorm dispatches!
// Grid: ((6552 + 2*N_kv) / 8, 1, 1), TG: 128 threads (4 simdgroups x 2 rows/sg = 8 rows/TG).
// Because 6552, 1024, 1056 are ALL divisible by 8, every TG belongs cleanly to ONE g in {0,1,2}!
kernel void bf16_gemv_qkv_3in_normed_m1(
    device const float*  y_3x       [[buffer(0)]], // [3, 2304] FP32
    device const float*  part_ss_3x [[buffer(1)]], // [3, 36] FP32
    device const ushort* w_norm0    [[buffer(2)]], // [2304] BF16
    device const ushort* w_norm1    [[buffer(3)]], // [2304] BF16
    device const ushort* w_norm2    [[buffer(4)]], // [2304] BF16
    device const bf8*    W_q        [[buffer(5)]], // [6552, 288] bf8
    device const bf8*    W_k        [[buffer(6)]], // [N_kv, 288] bf8
    device const bf8*    W_v        [[buffer(7)]], // [N_kv, 288] bf8
    device ushort*       Y_out      [[buffer(8)]], // [6552 + 2*N_kv] BF16
    constant Qkv3Params& p          [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint tg_row0 = tg_id * 8;
    uint N_tot = p.N_q + 2 * p.N_kv;
    if (tg_row0 >= N_tot) return;

    uint g;
    device const bf8* W_ptr;
    device const ushort* w_norm;
    uint lrow_base;
    if (tg_row0 < p.N_q) {
        g = 0; W_ptr = W_q; w_norm = w_norm0; lrow_base = tg_row0;
    } else if (tg_row0 < p.N_q + p.N_kv) {
        g = 1; W_ptr = W_k; w_norm = w_norm1; lrow_base = tg_row0 - p.N_q;
    } else {
        g = 2; W_ptr = W_v; w_norm = w_norm2; lrow_base = tg_row0 - p.N_q - p.N_kv;
    }

    // Cooperatively compute inv_rms from part_ss_3x[g, 0..35] and populate TG x_tg[2304] (4.6 KB)!
    threadgroup float s_inv;
    threadgroup bf8 x_tg[288]; // 288 * 8 = 2304 bfloat = 4608 bytes!
    if (sg == 0) {
        float ps = part_ss_3x[g * 36 + lane];
        if (lane < 4) ps += part_ss_3x[g * 36 + 32 + lane];
        float tot = simd_sum(ps);
        if (lane == 0) s_inv = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_inv;

    device const float4* y4 = (device const float4*)(y_3x + size_t(g) * 2304);
    device const bf8*    wn8 = (device const bf8*)w_norm;
    for (uint i = tid; i < 288; i += 128) {
        float4 ylo = y4[i * 2 + 0] * inv_rms;
        float4 yhi = y4[i * 2 + 1] * inv_rms;
        bf8 wn = wn8[i];
        bf8 xn;
        xn.lo = bfloat4(ylo * float4(wn.lo));
        xn.hi = bfloat4(yhi * float4(wn.hi));
        x_tg[i] = xn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lrow0 = lrow_base + sg * 2;
    uint row0  = tg_row0 + sg * 2;
    device const bf8* w0 = W_ptr + size_t(lrow0) * 288;
    device const bf8* w1 = W_ptr + size_t(lrow0 + 1) * 288;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < 288; i += 32) {
        bf8 x = x_tg[i];
        float4 xlo = float4(x.lo);
        float4 xhi = float4(x.hi);
        bf8 wb0 = w0[i];
        bf8 wb1 = w1[i];
        acc0 += dot(xlo, float4(wb0.lo)) + dot(xhi, float4(wb0.hi));
        acc1 += dot(xlo, float4(wb1.lo)) + dot(xhi, float4(wb1.hi));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        Y_out[row0]     = f32_to_bf16(acc0);
        Y_out[row0 + 1] = f32_to_bf16(acc1);
    }
}

// 16e) Super-fused MLP Entry + Msg Prep Cat (M=1): replaces 3 serial dispatches with 1!
// Grid: (1, 1, 1), TG: 256 threads.
kernel void super_mlp_entry_msg_prep_m1(
    device const float* res_f32    [[buffer(0)]], // [2304] FP32
    device const float* blocks     [[buffer(1)]], // [4, max_chunk, 2304] FP32
    device const float* query      [[buffer(2)]], // [2304] FP32
    device const float* messages   [[buffer(3)]], // [4, 2304] FP32 (uses slice 3!)
    device float*       mlp_in_out [[buffer(4)]], // [2304] FP32
    device ushort*      cat_out    [[buffer(5)]], // [4608] BF16
    constant SuperEntryParams& p   [[buffer(6)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float h_norm[2304];
    threadgroup float sbuf[8][8];

    uint d4 = p.D >> 2; // 576
    uint nsg = tg_sz / 32;
    threadgroup float4* hn4 = (threadgroup float4*)h_norm;
    device const float4* r4 = (device const float4*)res_f32;

    float ss = 0.0f;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 v = r4[i];
        hn4[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[0][s];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, float(p.D)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = sbuf[0][0];

    uint K = p.K;
    uint N = K + 1;
    float acc[5] = {0, 0, 0, 0, 0};
    device const float4* q4p = (device const float4*)query;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 nr = hn4[i] * inv_r;
        hn4[i] = nr;
        float4 qv = q4p[i];
        for (uint b = 0; b < K; ++b) {
            float4 bv = ((device const float4*)(blocks + size_t(b) * p.block_stride_rows * p.D))[i];
            acc[b] += dot(bv, qv);
        }
        acc[K] += dot(nr, qv);
    }
    for (uint b = 0; b < N; ++b) {
        float v = simd_sum(acc[b]);
        if (lane == 0) sbuf[b][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[5];
    float mx = -INFINITY;
    for (uint b = 0; b < N; ++b) {
        float t = 0.0f;
        for (uint s = 0; s < nsg; ++s) t += sbuf[b][s];
        w[b] = t * p.scale;
        mx = max(mx, w[b]);
    }
    float z = 0.0f;
    for (uint b = 0; b < N; ++b) {
        w[b] = metal::exp(w[b] - mx);
        z += w[b];
    }
    for (uint b = 0; b < N; ++b) w[b] /= z;

    float4 x_reg[3], m_reg[3];
    float ssx = 0.0f, ssm = 0.0f;
    uint ridx = 0;
    device const float4* msg3_4 = (device const float4*)(messages + size_t(3) * p.D);
    device float4* mlp4 = (device float4*)mlp_in_out;

    for (uint i = tid; i < d4; i += tg_sz) {
        float4 o = w[K] * hn4[i];
        for (uint b = 0; b < K; ++b) {
            float4 bv = ((device const float4*)(blocks + size_t(b) * p.block_stride_rows * p.D))[i];
            o += w[b] * bv;
        }
        mlp4[i] = o;
        float4 mv = msg3_4[i];
        x_reg[ridx] = o;
        m_reg[ridx] = mv;
        ssx += dot(o, o);
        ssm += dot(mv, mv);
        ridx++;
    }
    ssx = simd_sum(ssx);
    ssm = simd_sum(ssm);
    if (lane == 0) { sbuf[0][sg] = ssx; sbuf[1][sg] = ssm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tx = 0.0f, tm = 0.0f;
        for (uint s = 0; s < nsg; ++s) { tx += sbuf[0][s]; tm += sbuf[1][s]; }
        sbuf[0][0] = 1.0f / metal::precise::sqrt(tx / float(p.D) + p.eps);
        sbuf[1][0] = 1.0f / metal::precise::sqrt(tm / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invx = sbuf[0][0], invm = sbuf[1][0];

    device ushort4* cdst_x = (device ushort4*)cat_out;
    device ushort4* cdst_m = (device ushort4*)(cat_out + p.D);
    ridx = 0;
    for (uint i = tid; i < d4; i += tg_sz) {
        float4 xv = x_reg[ridx] * invx;
        float4 mv = m_reg[ridx] * invm;
        cdst_x[i] = ushort4(f32_to_bf16(xv.x), f32_to_bf16(xv.y), f32_to_bf16(xv.z), f32_to_bf16(xv.w));
        cdst_m[i] = ushort4(f32_to_bf16(mv.x), f32_to_bf16(mv.y), f32_to_bf16(mv.z), f32_to_bf16(mv.w));
        ridx++;
    }
}

// 16f) Wide 64-TG MessageGate MLP down_proj GEMV (M=1): [4608] @ [64, 4608]^T -> [64] BF16!
// Grid: (64, 1, 1), TG: 64 threads (2 simdgroups/row -> 9 bf8 loads/thread, ALL 60 CORES BUSY!)
kernel void msg_down_gemv_1x_m1(
    device const bf8* cat    [[buffer(0)]], // [576] bf8
    device const bf8* down_w [[buffer(1)]], // [64, 576] bf8
    device ushort*    z_out  [[buffer(2)]], // [64] BF16
    uint tgid [[threadgroup_position_in_grid]], // 0..63
    uint tid  [[thread_position_in_threadgroup]], // 0..63
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    device const bf8* wp = down_w + size_t(tgid) * 576;
    float acc = 0.0f;
    for (uint i = tid; i < 576; i += 64) {
        bf8 x = cat[i];
        bf8 w = wp[i];
        acc += dot(float4(x.lo), float4(w.lo)) + dot(float4(x.hi), float4(w.hi));
    }
    acc = simd_sum(acc);
    threadgroup float s_sg[2];
    if (lane == 0) s_sg[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        z_out[tgid] = f32_to_bf16(s_sg[0] + s_sg[1]);
    }
}

// 16g) MLP MessageGate Apply + Partial Sum-of-Squares (M=1)!
// Grid: (36, 1, 1), TG: 256 threads (64 rows/TG -> 36*64 = 2304 EXACT!)
kernel void msg_apply_1x_with_ss_m1(
    device const float*  mlp_in   [[buffer(0)]], // [2304] FP32
    device const float*  messages [[buffer(1)]], // [4, 2304] FP32 (uses slice 3!)
    device const ushort* z_in     [[buffer(2)]], // [64] BF16
    device const bf8*    fg_w     [[buffer(3)]], // [2304, 16] bf8 ([0..7]=forget, [8..15]=gain)
    device float*        y_out    [[buffer(4)]], // [2304] FP32
    device float*        part_ss  [[buffer(5)]], // [36] FP32
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float zs[64];
    if (tid < 64) zs[tid] = bf16_to_f32(z_in[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub   = lane >> 2;
    uint slane = lane & 3u;
    uint d     = tgid * 64 + sg * 8 + sub;

    device const bf8* wrow = fg_w + size_t(d) * 16;
    uint zoff = slane * 16;
    float4 z0 = *(threadgroup const float4*)(zs + zoff + 0);
    float4 z1 = *(threadgroup const float4*)(zs + zoff + 4);
    float4 z2 = *(threadgroup const float4*)(zs + zoff + 8);
    float4 z3 = *(threadgroup const float4*)(zs + zoff + 12);

    bf8 f0 = wrow[slane * 2 + 0];
    bf8 f1 = wrow[slane * 2 + 1];
    bf8 g0 = wrow[8 + slane * 2 + 0];
    bf8 g1 = wrow[8 + slane * 2 + 1];

    float df = dot(z0, float4(f0.lo)) + dot(z1, float4(f0.hi))
             + dot(z2, float4(f1.lo)) + dot(z3, float4(f1.hi));
    float dg = dot(z0, float4(g0.lo)) + dot(z1, float4(g0.hi))
             + dot(z2, float4(g1.lo)) + dot(z3, float4(g1.hi));

    df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 1);
    dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 1);

    float ysq = 0.0f;
    if (slane == 0) {
        float xv = mlp_in[d];
        float mv = messages[3 * 2304 + d];
        float yv = (1.0f - metal::precise::tanh(df)) * xv + metal::precise::tanh(dg) * mv;
        y_out[d] = yv;
        ysq = yv * yv;
    }
    ysq = simd_sum(ysq);
    threadgroup float sg_ss[8];
    if (lane == 0) sg_ss[sg] = ysq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        part_ss[tgid] = sg_ss[0] + sg_ss[1] + sg_ss[2] + sg_ss[3]
                      + sg_ss[4] + sg_ss[5] + sg_ss[6] + sg_ss[7];
    }
}

// 16h) Fused MLP RMSNorm (from msg y + part_ss) + Wide 64-TG MoE Router Logits (M=1)!
// ELIMINATES ALL 24 MLP rmsnorm dispatches AND widens router from 32 -> 64 TGs (all 60 cores)!
// Grid: (64, 1, 1), TG: 128 threads (2 experts/TG, 2 simdgroups per expert!).
kernel void moe_router_logits_from_y_m1(
    device const float*  y_f32        [[buffer(0)]], // [2304] FP32
    device const float*  part_ss      [[buffer(1)]], // [36] FP32
    device const ushort* mlp_norm_w   [[buffer(2)]], // [2304] BF16
    device const bf8*    router_w     [[buffer(3)]], // [128, 288] bf8
    device const float*  router_bias  [[buffer(4)]], // [128] FP32
    device ushort*       mlp_norm_out [[buffer(5)]], // [2304] BF16 (for w13!)
    device float*        scores_out   [[buffer(6)]], // [256] FP32: [0..127]=score, [128..255]=biased
    uint tgid [[threadgroup_position_in_grid]],      // 0..63
    uint tid  [[thread_position_in_threadgroup]],    // 0..127
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_inv;
    threadgroup bf8 x_tg[288]; // 4.6 KB
    if (sg == 0) {
        float ps = part_ss[lane];
        if (lane < 4) ps += part_ss[32 + lane];
        float tot = simd_sum(ps);
        if (lane == 0) s_inv = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_inv;

    device const float4* y4  = (device const float4*)y_f32;
    device const bf8*    wn8 = (device const bf8*)mlp_norm_w;
    for (uint i = tid; i < 288; i += 128) {
        float4 ylo = y4[i * 2 + 0] * inv_rms;
        float4 yhi = y4[i * 2 + 1] * inv_rms;
        bf8 wn = wn8[i];
        bf8 xn;
        xn.lo = bfloat4(ylo * float4(wn.lo));
        xn.hi = bfloat4(yhi * float4(wn.hi));
        x_tg[i] = xn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each TG writes its own disjoint 36-element slice of mlp_norm_out (64 * 36 = 2304 EXACT!)
    if (tid < 36) {
        uint d = tgid * 36 + tid;
        threadgroup const ushort* xs = (threadgroup const ushort*)x_tg;
        mlp_norm_out[d] = xs[d];
    }

    // 2 experts per TG, 2 simdgroups (64 threads) per expert!
    uint e_local = sg >> 1;      // 0 or 1
    uint sub_sg  = sg & 1u;      // 0 or 1
    uint e = tgid * 2 + e_local;
    device const bf8* wp = router_w + size_t(e) * 288;

    float acc = 0.0f;
    for (uint i = sub_sg * 32 + lane; i < 288; i += 64) {
        bf8 x = x_tg[i];
        bf8 w = wp[i];
        acc += dot(float4(x.lo), float4(w.lo)) + dot(float4(x.hi), float4(w.hi));
    }
    acc = simd_sum(acc);
    threadgroup float rbuf[2][2];
    if (lane == 0) rbuf[e_local][sub_sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2) {
        uint eo = tgid * 2 + tid;
        float x = rbuf[tid][0] + rbuf[tid][1];
        float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        float sc = (x < 0.0f) ? y : (1.0f - y);
        scores_out[eo]       = sc;
        scores_out[128 + eo] = sc + router_bias[eo];
    }
}

// 16i) Wide 64-TG MoE Router Pre-Scored (non-message visits, M=1) using 128-bit bf8 loads!
// Grid: (64, 1, 1), TG: 128 threads (2 experts/TG, 2 simdgroups/expert!)
kernel void moe_router_logits_wide_m1(
    device const bf8*   x           [[buffer(0)]], // [288] bf8
    device const bf8*   router_w    [[buffer(1)]], // [128, 288] bf8
    device const float* router_bias [[buffer(2)]], // [128] FP32
    device float*       scores_out  [[buffer(3)]], // [256] FP32: [0..127]=score, [128..255]=biased
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint e_local = sg >> 1;
    uint sub_sg  = sg & 1u;
    uint e = tgid * 2 + e_local;
    device const bf8* wp = router_w + size_t(e) * 288;

    float acc = 0.0f;
    for (uint i = sub_sg * 32 + lane; i < 288; i += 64) {
        bf8 xv = x[i];
        bf8 wv = wp[i];
        acc += dot(float4(xv.lo), float4(wv.lo)) + dot(float4(xv.hi), float4(wv.hi));
    }
    acc = simd_sum(acc);
    threadgroup float rbuf[2][2];
    if (lane == 0) rbuf[e_local][sub_sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2) {
        uint eo = tgid * 2 + tid;
        float lv = rbuf[tid][0] + rbuf[tid][1];
        float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(lv)));
        float sc = (lv < 0.0f) ? y : (1.0f - y);
        scores_out[eo]       = sc;
        scores_out[128 + eo] = sc + router_bias[eo];
    }
}

// 16j) Loop Pass Reset (M=1): fuses 3 pass-boundary ops into 1 dispatch!
// Grid: (1, 1, 1), TG: 256 threads.
kernel void loop_pass_reset_m1(
    device const float*  block2         [[buffer(0)]], // blocks[2, 0, :] FP32
    device const ushort* prelude_h      [[buffer(1)]], // [2304] BF16
    device ushort*       buf_h          [[buffer(2)]], // [2304] BF16 (in: pass end h, out: prelude_h)
    device float*        msg_bank_block [[buffer(3)]], // [2304] FP32
    device float*        msg_bank_part  [[buffer(4)]], // [2304] FP32
    constant float&      eps            [[buffer(5)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    device const float4*  b2_4   = (device const float4*)block2;
    device const ushort4* ph4    = (device const ushort4*)prelude_h;
    device ushort4*       h4     = (device ushort4*)buf_h;
    device float4*        mbb4   = (device float4*)msg_bank_block;
    device float4*        mbp4   = (device float4*)msg_bank_part;

    float4 hv[3];
    float ss = 0.0f;
    uint ridx = 0;
    for (uint i = tid; i < 576; i += tg_sz) {
        mbb4[i] = b2_4[i];
        ushort4 hb = h4[i];
        float4 v = float4(bf16_to_f32(hb.x), bf16_to_f32(hb.y), bf16_to_f32(hb.z), bf16_to_f32(hb.w));
        hv[ridx++] = v;
        ss += dot(v, v);
        h4[i] = ph4[i];
    }
    ss = simd_sum(ss);
    threadgroup float sbuf[8];
    if (lane == 0) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4] + sbuf[5] + sbuf[6] + sbuf[7];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    ridx = 0;
    for (uint i = tid; i < 576; i += tg_sz) {
        mbp4[i] = hv[ridx++] * inv;
    }
}

// 16k) Ultra-Fast FlashAttention Decode (16 half-warps x 16 lanes/key x 128-bit bf8 + exp2 + 2-key blocked)!
// Grid: (nsplits, 24, M), TG: 256 threads (8 simdgroups = 16 half-warps!).
// 16 half-warps read 16 consecutive keys in lockstep -> 100% coalesced 4KB sequential reads!
kernel void flash_attn_decode_fast(
    device const bf8*    Q        [[buffer(0)]], // [M, 24, 16] bf8 (128 BF16/head)
    device const bf8*    K_cache  [[buffer(1)]], // [8, kv_cap, 16] bf8
    device const bf8*    V_cache  [[buffer(2)]], // [8, kv_cap, 16] bf8
    device const ushort* rel_bias [[buffer(3)]], // [M, 24, 1024] BF16
    device const ushort* sinks    [[buffer(4)]], // [M, 24] BF16
    device const ushort* gate     [[buffer(5)]], // [M, 3072] BF16
    device ushort*       out      [[buffer(6)]], // [M, 3072] BF16
    device float*        part_out [[buffer(7)]], // [M, 24, num_splits, 128] FP32
    device float*        part_ml  [[buffer(8)]], // [M, 24, num_splits, 2] FP32 (log2 max, sum)
    constant AttnParams& p        [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=split, y=head, z=m
    uint  tid  [[thread_index_in_threadgroup]] // 0..255
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint split = tgid.x;
    uint h     = tgid.y;
    uint m     = tgid.z;
    uint kvh   = h / 3;
    uint hw    = tid >> 4;  // 0..15 (16 half-warps)
    uint hlane = tid & 15u; // 0..15 (16 lanes x 8 elems = 128 head_dim!)

    uint q_pos   = p.pos_start + m;
    uint k_begin = (p.window > 0 && q_pos >= p.window) ? (q_pos - p.window + 1) : 0;
    uint k_end   = q_pos + 1;
    uint total_k = k_end - k_begin;

    uint chunk   = (total_k + p.num_splits - 1) / p.num_splits;
    uint s_begin = k_begin + split * chunk;
    uint s_end   = min(k_end, s_begin + chunk);

    float qscale = p.scale * LOG2E;
    bf8 qb = Q[(size_t(m) * 24 + h) * 16 + hlane];
    float4 qlo = float4(qb.lo) * qscale;
    float4 qhi = float4(qb.hi) * qscale;

    device const bf8*    kh = K_cache + size_t(kvh) * p.kv_cap * 16;
    device const bf8*    vh = V_cache + size_t(kvh) * p.kv_cap * 16;
    device const ushort* rb = rel_bias + (size_t(m) * 24 + h) * 1024;
    uint mask_ring = p.kv_cap - 1;

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    float4 alo = float4(0.0f);
    float4 ahi = float4(0.0f);

    if (split == 0 && hw == 0) {
        row_max = bf16_to_f32(sinks[size_t(m) * 24 + h]) * LOG2E;
        row_sum = 1.0f;
    }

    // 2-key blocked online softmax with single exp2 rescaling per 2 keys!
    uint kpos = s_begin + hw;
    for (; kpos + 16 < s_end; kpos += 32) {
        uint slot0 = p.is_ring ? (kpos & mask_ring) : kpos;
        uint slot1 = p.is_ring ? ((kpos + 16) & mask_ring) : (kpos + 16);

        bf8 k0 = kh[size_t(slot0) * 16 + hlane];
        bf8 k1 = kh[size_t(slot1) * 16 + hlane];

        float s0 = dot(qlo, float4(k0.lo)) + dot(qhi, float4(k0.hi));
        float s1 = dot(qlo, float4(k1.lo)) + dot(qhi, float4(k1.hi));
        s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4);
        s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
        s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4);
        s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);

        uint d0 = q_pos - kpos;
        uint d1 = q_pos - (kpos + 16);
        if (d0 < 1024) s0 += bf16_to_f32(rb[d0]) * LOG2E;
        if (d1 < 1024) s1 += bf16_to_f32(rb[d1]) * LOG2E;

        float new_max = max(row_max, max(s0, s1));
        float alpha = (row_max == -INFINITY) ? 0.0f : metal::exp2(row_max - new_max);
        float w0 = metal::exp2(s0 - new_max);
        float w1 = metal::exp2(s1 - new_max);
        row_sum = row_sum * alpha + w0 + w1;
        row_max = new_max;

        bf8 v0 = vh[size_t(slot0) * 16 + hlane];
        bf8 v1 = vh[size_t(slot1) * 16 + hlane];
        alo = alo * alpha + w0 * float4(v0.lo) + w1 * float4(v1.lo);
        ahi = ahi * alpha + w0 * float4(v0.hi) + w1 * float4(v1.hi);
    }
    if (kpos < s_end) {
        uint slot0 = p.is_ring ? (kpos & mask_ring) : kpos;
        bf8 k0 = kh[size_t(slot0) * 16 + hlane];
        float s0 = dot(qlo, float4(k0.lo)) + dot(qhi, float4(k0.hi));
        s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4);
        s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
        uint d0 = q_pos - kpos;
        if (d0 < 1024) s0 += bf16_to_f32(rb[d0]) * LOG2E;
        float new_max = max(row_max, s0);
        float alpha = (row_max == -INFINITY) ? 0.0f : metal::exp2(row_max - new_max);
        float w0 = metal::exp2(s0 - new_max);
        row_sum = row_sum * alpha + w0;
        row_max = new_max;
        bf8 v0 = vh[size_t(slot0) * 16 + hlane];
        alo = alo * alpha + w0 * float4(v0.lo);
        ahi = ahi * alpha + w0 * float4(v0.hi);
    }

    threadgroup float hw_max[16];
    threadgroup float hw_sum[16];
    threadgroup float hw_acc[16][128]; // 8 KB

    if (hlane == 0) {
        hw_max[hw] = row_max;
        hw_sum[hw] = row_sum;
    }
    uint dbase = hlane * 8;
    hw_acc[hw][dbase + 0] = alo.x; hw_acc[hw][dbase + 1] = alo.y;
    hw_acc[hw][dbase + 2] = alo.z; hw_acc[hw][dbase + 3] = alo.w;
    hw_acc[hw][dbase + 4] = ahi.x; hw_acc[hw][dbase + 5] = ahi.y;
    hw_acc[hw][dbase + 6] = ahi.z; hw_acc[hw][dbase + 7] = ahi.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128) {
        float gmax = -INFINITY;
        for (uint s = 0; s < 16; ++s) gmax = max(gmax, hw_max[s]);
        float gsum = 0.0f;
        float gacc = 0.0f;
        for (uint s = 0; s < 16; ++s) {
            if (hw_sum[s] > 0.0f) {
                float fac = metal::exp2(hw_max[s] - gmax);
                gsum += hw_sum[s] * fac;
                gacc += hw_acc[s][tid] * fac;
            }
        }
        if (p.num_splits == 1) {
            float val = bf16_to_f32(f32_to_bf16(metal::precise::divide(gacc, gsum)));
            float gv  = bf16_to_f32(gate[size_t(m) * 3072 + h * 128 + tid]);
            out[size_t(m) * 3072 + h * 128 + tid] = f32_to_bf16(val * fast_sigmoid(gv));
        } else {
            size_t base = (size_t(m) * 24 + h) * p.num_splits + split;
            part_out[base * 128 + tid] = gacc;
            if (tid == 0) {
                // Convert log2 max back to natural-log max for flash_attn_splitkv_reduce_gated compatibility!
                constexpr float LN2 = 0.6931471805599453f;
                part_ml[base * 2 + 0] = gmax * LN2;
                part_ml[base * 2 + 1] = gsum;
            }
        }
    }
}

// 16l) GQA-3 Grouped FlashAttention Decode: 1 TG handles ALL 3 Q-heads sharing 1 KV-head!
// 3x LESS KV CACHE DRAM BANDWIDTH!
// Grid: (nsplits, 8, M), TG: 256 threads (16 half-warps!).
kernel void flash_attn_decode_gqa3(
    device const bf8*    Q        [[buffer(0)]], // [M, 24, 16] bf8
    device const bf8*    K_cache  [[buffer(1)]], // [8, kv_cap, 16] bf8
    device const bf8*    V_cache  [[buffer(2)]], // [8, kv_cap, 16] bf8
    device const ushort* rel_bias [[buffer(3)]], // [M, 24, 1024] BF16
    device const ushort* sinks    [[buffer(4)]], // [M, 24] BF16
    device const ushort* gate     [[buffer(5)]], // [M, 3072] BF16
    device ushort*       out      [[buffer(6)]], // [M, 3072] BF16
    device float*        part_out [[buffer(7)]], // [M, 24, num_splits, 128] FP32
    device float*        part_ml  [[buffer(8)]], // [M, 24, num_splits, 2] FP32
    constant AttnParams& p        [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=split, y=kvh(0..7), z=m
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    uint split = tgid.x;
    uint kvh   = tgid.y;
    uint m     = tgid.z;
    uint h0    = kvh * 3;
    uint hw    = tid >> 4;
    uint hlane = tid & 15u;

    uint q_pos   = p.pos_start + m;
    uint k_begin = (p.window > 0 && q_pos >= p.window) ? (q_pos - p.window + 1) : 0;
    uint k_end   = q_pos + 1;
    uint total_k = k_end - k_begin;

    uint chunk   = (total_k + p.num_splits - 1) / p.num_splits;
    uint s_begin = k_begin + split * chunk;
    uint s_end   = min(k_end, s_begin + chunk);

    float qscale = p.scale * LOG2E;
    float4 qlo[3], qhi[3];
    float  rmax[3], rsum[3];
    float4 alo[3], ahi[3];
    for (uint g = 0; g < 3; ++g) {
        bf8 qb = Q[(size_t(m) * 24 + h0 + g) * 16 + hlane];
        qlo[g] = float4(qb.lo) * qscale;
        qhi[g] = float4(qb.hi) * qscale;
        if (split == 0 && hw == 0) {
            rmax[g] = bf16_to_f32(sinks[size_t(m) * 24 + h0 + g]) * LOG2E;
            rsum[g] = 1.0f;
        } else {
            rmax[g] = -INFINITY;
            rsum[g] = 0.0f;
        }
        alo[g] = float4(0.0f);
        ahi[g] = float4(0.0f);
    }

    device const bf8*    kh = K_cache + size_t(kvh) * p.kv_cap * 16;
    device const bf8*    vh = V_cache + size_t(kvh) * p.kv_cap * 16;
    device const ushort* rb0 = rel_bias + (size_t(m) * 24 + h0 + 0) * 1024;
    device const ushort* rb1 = rel_bias + (size_t(m) * 24 + h0 + 1) * 1024;
    device const ushort* rb2 = rel_bias + (size_t(m) * 24 + h0 + 2) * 1024;
    uint mask_ring = p.kv_cap - 1;

    for (uint kpos = s_begin + hw; kpos < s_end; kpos += 16) {
        uint slot = p.is_ring ? (kpos & mask_ring) : kpos;
        bf8 kv = kh[size_t(slot) * 16 + hlane];
        float4 klo = float4(kv.lo);
        float4 khi = float4(kv.hi);

        float s0 = dot(qlo[0], klo) + dot(qhi[0], khi);
        float s1 = dot(qlo[1], klo) + dot(qhi[1], khi);
        float s2 = dot(qlo[2], klo) + dot(qhi[2], khi);

        s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
        s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);
        s2 += simd_shuffle_xor(s2, 8); s2 += simd_shuffle_xor(s2, 4); s2 += simd_shuffle_xor(s2, 2); s2 += simd_shuffle_xor(s2, 1);

        uint dist = q_pos - kpos;
        if (dist < 1024) {
            s0 += bf16_to_f32(rb0[dist]) * LOG2E;
            s1 += bf16_to_f32(rb1[dist]) * LOG2E;
            s2 += bf16_to_f32(rb2[dist]) * LOG2E;
        }

        bf8 vv = vh[size_t(slot) * 16 + hlane];
        float4 vlo = float4(vv.lo);
        float4 vhi = float4(vv.hi);

        float sc[3] = {s0, s1, s2};
        for (uint g = 0; g < 3; ++g) {
            float nm = max(rmax[g], sc[g]);
            float al = (rmax[g] == -INFINITY) ? 0.0f : metal::exp2(rmax[g] - nm);
            float w  = metal::exp2(sc[g] - nm);
            rsum[g] = rsum[g] * al + w;
            rmax[g] = nm;
            alo[g]  = alo[g] * al + w * vlo;
            ahi[g]  = ahi[g] * al + w * vhi;
        }
    }

    threadgroup float hw_max[16];
    threadgroup float hw_sum[16];
    threadgroup float hw_acc[16][128]; // Reused 3x = only 8 KB!

    uint dbase = hlane * 8;
    for (uint g = 0; g < 3; ++g) {
        if (hlane == 0) { hw_max[hw] = rmax[g]; hw_sum[hw] = rsum[g]; }
        hw_acc[hw][dbase + 0] = alo[g].x; hw_acc[hw][dbase + 1] = alo[g].y;
        hw_acc[hw][dbase + 2] = alo[g].z; hw_acc[hw][dbase + 3] = alo[g].w;
        hw_acc[hw][dbase + 4] = ahi[g].x; hw_acc[hw][dbase + 5] = ahi[g].y;
        hw_acc[hw][dbase + 6] = ahi[g].z; hw_acc[hw][dbase + 7] = ahi[g].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128) {
            uint h = h0 + g;
            float gmax = -INFINITY;
            for (uint s = 0; s < 16; ++s) gmax = max(gmax, hw_max[s]);
            float gsum = 0.0f, gacc = 0.0f;
            for (uint s = 0; s < 16; ++s) {
                if (hw_sum[s] > 0.0f) {
                    float fac = metal::exp2(hw_max[s] - gmax);
                    gsum += hw_sum[s] * fac;
                    gacc += hw_acc[s][tid] * fac;
                }
            }
            if (p.num_splits == 1) {
                float val = bf16_to_f32(f32_to_bf16(metal::precise::divide(gacc, gsum)));
                float gv  = bf16_to_f32(gate[size_t(m) * 3072 + h * 128 + tid]);
                out[size_t(m) * 3072 + h * 128 + tid] = f32_to_bf16(val * fast_sigmoid(gv));
            } else {
                size_t base = (size_t(m) * 24 + h) * p.num_splits + split;
                part_out[base * 128 + tid] = gacc;
                if (tid == 0) {
                    part_ml[base * 2 + 0] = gmax * LN2;
                    part_ml[base * 2 + 1] = gsum;
                }
            }
        }
        if (g < 2) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 16m) Upgraded NVFP4 w13 + Top-8 (M=1): 16 gate/up pairs/TG (576 TGs -> 4x fewer top8_select calls!)
// + TG-cached X (4.6 KB) + 128-bit uint4 loads (32 nibbles = 2 blocks per load, 9 loads/lane EXACT)!
// Grid: (1152 / 16 = 72, 8, 1) = 576 TGs, TG: 128 threads.
inline float dot16_nvfp4_tg(uint2 w8, uchar scale_u8, threadgroup const bfloat4* x4) {
    uint w0 = w8.x;
    uint w1 = w8.y;
    float acc = dot(float4(unpack_e2m1_pair(w0),      unpack_e2m1_pair(w0 >> 4)),  float4(x4[0]))
              + dot(float4(unpack_e2m1_pair(w0 >> 8), unpack_e2m1_pair(w0 >> 12)), float4(x4[1]))
              + dot(float4(unpack_e2m1_pair(w1),      unpack_e2m1_pair(w1 >> 4)),  float4(x4[2]))
              + dot(float4(unpack_e2m1_pair(w1 >> 8), unpack_e2m1_pair(w1 >> 12)), float4(x4[3]));
    return acc * e4m3fn_fast_m8(scale_u8);
}

kernel void moe_w13_nvfp4_fused_top8_v2(
    device const bf8*    X           [[buffer(0)]], // [288] bf8
    device const float*  r_logits    [[buffer(1)]], // [128] FP32
    device const float*  r_bias      [[buffer(2)]], // [128] FP32
    device int*          g_top_idx   [[buffer(3)]], // [8] int32
    device float*        g_top_w     [[buffer(4)]], // [8] FP32
    device const uint2*  w13_q       [[buffer(5)]], // [128, 2304, 144] uint2
    device const uchar*  w13_s       [[buffer(6)]], // [128, 2304, 144] uchar
    device const float*  w13_gs      [[buffer(7)]], // [128] FP32
    device ushort*       act_out     [[buffer(8)]], // [8, 1152] BF16
    constant float&      route_scale [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],    // x = 0..143 (8 pairs/TG = 1152 TGs!), y = k (0..7)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int   s_idx[8];
    threadgroup float s_w[8];
    threadgroup bf8   x_tg[288]; // 4.6 KB

    if (sg == 0) {
        select_top8_warp(r_logits, r_bias, route_scale, lane, s_idx, s_w);
    }
    for (uint i = tid; i < 288; i += 128) {
        x_tg[i] = X[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tgid.x == 0 && tgid.y == 0 && tid < 8) {
        g_top_idx[tid] = s_idx[tid];
        g_top_w[tid]   = s_w[tid];
    }

    uint k = tgid.y;
    int e  = s_idx[k];
    float gs = w13_gs[e];

    // 16 lanes/row (1 gate/up pair per simdgroup) x 2 passes = 8 pairs/TG -> 1152 TGs!
    uint is_up = lane >> 4;
    uint slane = lane & 15u;
    threadgroup const bfloat4* x4_tg = (threadgroup const bfloat4*)x_tg;

    for (uint pass = 0; pass < 2; ++pass) {
        uint j = tgid.x * 8 + pass * 4 + sg;
        uint row = 2 * j + is_up;
        size_t row_off = (size_t(e) * 2304 + row) * 144;
        device const uint2* wp = w13_q + row_off;
        device const uchar* sp = w13_s + row_off;

        float acc = 0.0f;
        for (uint b = slane; b < 144; b += 16) {
            acc += dot16_nvfp4_tg(wp[b], sp[b], x4_tg + b * 4);
        }
        acc += simd_shuffle_xor(acc, 8);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);

        float up_val = simd_shuffle(acc, 16);
        if (lane == 0) {
            float g = bf16_to_f32(f32_to_bf16(acc * gs));
            float u = bf16_to_f32(f32_to_bf16(up_val * gs));
            float g_cap = metal::precise::tanh(g / 4.0f) * 4.0f;
            float u_cap = metal::precise::tanh(u / 25.0f) * 25.0f;
            act_out[size_t(k) * 1152 + j] = f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap);
        }
    }
}

// ============================================================================
// 17. SPRINT 3 E3a: 576-TG EXPERT-PARALLEL MOE W2 + 576-TG WIDE O-PROJ
// ============================================================================

// 17a) 576-TG Expert-Parallel NVFP4 w2 + weighted reduce + post_mlp_sconv + residual (M=1)!
// Grid: (2304 / 4 = 576, 1, 1), TG: 256 threads = 8 simdgroups = 1 SIMDGROUP PER EXPERT (k=0..7)!
// 4 output rows/TG, 8 lanes/row -> 9 EXACT blocks per lane, ZERO serial expert loop, 128B TG SRAM!
kernel void moe_w2_nvfp4_fast_sconv(
    device const ushort* act_in     [[buffer(0)]], // [8, 1152] BF16
    device const int*    top_idx    [[buffer(1)]], // [8] int32
    device const float*  top_w      [[buffer(2)]], // [8] FP32
    device const uint2*  w2_q       [[buffer(3)]], // [128, 2304, 72] uint2 (nibble-packed!)
    device const uchar*  w2_s       [[buffer(4)]], // [128, 2304, 72] F8_E4M3
    device const float*  w2_gs      [[buffer(5)]], // [128] FP32 (pre-scaled by 2^22!)
    device const ushort* conv_w     [[buffer(6)]], // [2304, 4] BF16
    device ushort*       conv_state [[buffer(7)]], // [3, 2304] BF16
    device const float*  res_f32    [[buffer(8)]], // [2304] FP32
    device ushort*       h_out      [[buffer(9)]], // [2304] BF16
    uint tgid [[threadgroup_position_in_grid]],    // 0..575
    uint tid  [[thread_index_in_threadgroup]],     // 0..255
    uint lane [[thread_index_in_simdgroup]],       // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]   // 0..7 == expert slot k!
) {
    uint sub   = lane >> 3; // 0..3 (4 output rows per TG)
    uint slane = lane & 7u; // 0..7 (8 lanes per row -> 72 / 8 = 9 blocks EXACT!)
    uint d     = tgid * 4 + sub;
    uint k     = sg;

    int   e  = top_idx[k];
    float rw = top_w[k];
    size_t row_off = (size_t(e) * 2304 + d) * 72;
    device const uint2*  wp = w2_q + row_off;
    device const uchar*  sp = w2_s + row_off;
    device const ushort* ap = act_in + size_t(k) * 1152;

    float acc = 0.0f;
    for (uint b = slane; b < 72; b += 8) {
        acc += dot16_nvfp4(wp[b], sp[b], ap + b * 16);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    threadgroup float s_out[8][4]; // 128 bytes!
    if (slane == 0) {
        float exp_out = bf16_to_f32(f32_to_bf16(acc * w2_gs[e]));
        s_out[k][sub] = exp_out * rw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4) {
        uint dout = tgid * 4 + tid;
        float final_acc = s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid]
                        + s_out[4][tid] + s_out[5][tid] + s_out[6][tid] + s_out[7][tid];
        constexpr float sqrt5 = 2.2360679774997898f;
        float x = bf16_to_f32(f32_to_bf16(final_acc));
        ushort4 cw = *(device const ushort4*)(conv_w + dout * 4);
        float s0 = bf16_to_f32(conv_state[0 * 2304 + dout]);
        float s1 = bf16_to_f32(conv_state[1 * 2304 + dout]);
        float s2 = bf16_to_f32(conv_state[2 * 2304 + dout]);
        float cv = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(cw.x) * s0 + bf16_to_f32(cw.y) * s1 + bf16_to_f32(cw.z) * s2 + bf16_to_f32(cw.w) * x
        ));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5))) + res_f32[dout];
        conv_state[0 * 2304 + dout] = f32_to_bf16(s1);
        conv_state[1 * 2304 + dout] = f32_to_bf16(s2);
        conv_state[2 * 2304 + dout] = f32_to_bf16(x);
        h_out[dout] = f32_to_bf16(out_val);
    }
}

// 17b) 576-TG Expert-Parallel MXFP8 w2 + weighted reduce + post_mlp_sconv + residual (M=1)!
// Grid: (576, 1, 1), TG: 256 threads = 8 simdgroups = 1 SIMDGROUP PER EXPERT!
kernel void moe_w2_mxfp8_fast_sconv(
    device const ushort* act_in     [[buffer(0)]],
    device const int*    top_idx    [[buffer(1)]],
    device const float*  top_w      [[buffer(2)]],
    device const uchar*  w2_q       [[buffer(3)]], // [128, 2304, 1152] byte-packed E4M3
    device const uchar*  w2_s       [[buffer(4)]], // [128, 2304, 36] UE8M0
    device const ushort* conv_w     [[buffer(5)]],
    device ushort*       conv_state [[buffer(6)]],
    device const float*  res_f32    [[buffer(7)]],
    device ushort*       h_out      [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint sub   = lane >> 3;
    uint slane = lane & 7u;
    uint d     = tgid * 4 + sub;
    uint k     = sg;

    int   e  = top_idx[k];
    float rw = top_w[k];
    device const uchar*  wp = w2_q + (size_t(e) * 2304 + d) * 1152;
    device const uchar*  sp = w2_s + (size_t(e) * 2304 + d) * 36;
    device const ushort* ap = act_in + size_t(k) * 1152;

    float acc = 0.0f;
    for (uint b = slane; b < 36; b += 8) {
        acc += dot32_mxfp8(wp + b * 32, sp[b], ap + b * 32);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    threadgroup float s_out[8][4];
    if (slane == 0) {
        float exp_out = bf16_to_f32(f32_to_bf16(acc));
        s_out[k][sub] = exp_out * rw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4) {
        uint dout = tgid * 4 + tid;
        float final_acc = s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid]
                        + s_out[4][tid] + s_out[5][tid] + s_out[6][tid] + s_out[7][tid];
        constexpr float sqrt5 = 2.2360679774997898f;
        float x = bf16_to_f32(f32_to_bf16(final_acc));
        ushort4 cw = *(device const ushort4*)(conv_w + dout * 4);
        float s0 = bf16_to_f32(conv_state[0 * 2304 + dout]);
        float s1 = bf16_to_f32(conv_state[1 * 2304 + dout]);
        float s2 = bf16_to_f32(conv_state[2 * 2304 + dout]);
        float cv = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(cw.x) * s0 + bf16_to_f32(cw.y) * s1 + bf16_to_f32(cw.z) * s2 + bf16_to_f32(cw.w) * x
        ));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5))) + res_f32[dout];
        conv_state[0 * 2304 + dout] = f32_to_bf16(s1);
        conv_state[1 * 2304 + dout] = f32_to_bf16(s2);
        conv_state[2 * 2304 + dout] = f32_to_bf16(x);
        h_out[dout] = f32_to_bf16(out_val);
    }
}

// 17c) 576-TG Wide O-Proj + Post-Attention SConv (1 row/sg = 4 rows/TG -> 576 TGs saturating 60 cores!)
kernel void bf16_gemv_m1_post_sconv_wide(
    device const bf8*    X          [[buffer(0)]], // [384] bf8 (3072 BF16)
    device const bf8*    W          [[buffer(1)]], // [2304, 384] bf8
    device const ushort* conv_w     [[buffer(2)]], // [2304, 4] BF16
    device ushort*       conv_state [[buffer(3)]], // [3, 2304] BF16
    device const ushort* res_bf16   [[buffer(4)]], // [2304] BF16
    device float*        out_f32    [[buffer(5)]], // [2304] FP32
    constant OProjSconvParams& p    [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],   // 0..575
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint d = tg_id * 4 + sg;
    if (d >= p.N) return;
    uint k8 = p.K >> 3;
    device const bf8* w0 = W + size_t(d) * k8;
    float acc = 0.0f;
    for (uint i = lane; i < k8; i += 32) {
        bf8 xb = X[i];
        bf8 wb = w0[i];
        acc += dot(float4(xb.lo), float4(wb.lo)) + dot(float4(xb.hi), float4(wb.hi));
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        constexpr float sqrt5 = 2.2360679774997898f;
        float x = bf16_to_f32(f32_to_bf16(acc));
        ushort4 cw = *(device const ushort4*)(conv_w + d * 4);
        float s0 = bf16_to_f32(conv_state[0 * p.N + d]);
        float s1 = bf16_to_f32(conv_state[1 * p.N + d]);
        float s2 = bf16_to_f32(conv_state[2 * p.N + d]);
        float cv = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(cw.x) * s0 + bf16_to_f32(cw.y) * s1 + bf16_to_f32(cw.z) * s2 + bf16_to_f32(cw.w) * x
        ));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
        conv_state[0 * p.N + d] = f32_to_bf16(s1);
        conv_state[1 * p.N + d] = f32_to_bf16(s2);
        conv_state[2 * p.N + d] = f32_to_bf16(x);
        if (p.add_residual_bf16) out_val += bf16_to_f32(res_bf16[d]);
        out_f32[d] = out_val;
    }
}

// ============================================================================
// 18. SPRINT 3 E3b: ZERO-EXP PRE-SCORED W13 + 288-TH REGISTER-RESIDENT ENTRIES
// ============================================================================

// Zero-exp 32-lane Top-8 selector reading pre-computed score[0..127] and biased[128..255]!
inline void select_top8_prescored_warp(
    device const float* scores_and_biased, // [256]: [0..127]=score, [128..255]=biased
    float route_scale,
    uint lane,
    threadgroup int* out_idx,
    threadgroup float* out_w
) {
    float biased[4];
    for (int i = 0; i < 4; ++i) {
        biased[i] = scores_and_biased[128 + int(lane) + 32 * i];
    }
    float w[8];
    for (int k = 0; k < 8; ++k) {
        float best = -INFINITY;
        int best_e = 128;
        for (int i = 0; i < 4; ++i) {
            int e = int(lane) + 32 * i;
            if (biased[i] > best || (biased[i] == best && e < best_e)) {
                best = biased[i];
                best_e = e;
            }
        }
        float top = simd_max(best);
        int winner = simd_min(best == top ? best_e : 128);
        for (int i = 0; i < 4; ++i) {
            if (int(lane) + 32 * i == winner) biased[i] = -INFINITY;
        }
        if (lane == 0) {
            out_idx[k] = winner;
            w[k] = scores_and_biased[winner];
        }
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int k = 0; k < 8; ++k) total += w[k];
        float inv = route_scale / (total + 1e-20f);
        for (int k = 0; k < 8; ++k) out_w[k] = w[k] * inv;
    }
}

// 18a) 2304-TG NVFP4 w13 + Zero-Exp Pre-Scored Top-8 (ZERO x_tg, ZERO exp, 16 lanes/row, max occupancy!)
// Grid: (1152 / 4 = 288, 8, 1) = 2304 TGs, TG: 128 threads.
kernel void moe_w13_nvfp4_fast_2304(
    device const ushort* X           [[buffer(0)]], // [2304] BF16
    device const float*  r_scores    [[buffer(1)]], // [256] FP32 (pre-scored!)
    device int*          g_top_idx   [[buffer(2)]], // [8] int32
    device float*        g_top_w     [[buffer(3)]], // [8] FP32
    device const uint2*  w13_q       [[buffer(4)]], // [128, 2304, 144] uint2 (nibble-packed!)
    device const uchar*  w13_s       [[buffer(5)]], // [128, 2304, 144] uchar
    device const float*  w13_gs      [[buffer(6)]], // [128] FP32 (pre-scaled by 2^22!)
    device ushort*       act_out     [[buffer(7)]], // [8, 1152] BF16
    constant float&      route_scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int   s_idx[8];
    threadgroup float s_w[8];
    if (sg == 0) {
        select_top8_prescored_warp(r_scores, route_scale, lane, s_idx, s_w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgid.x == 0 && tgid.y == 0 && sg == 0 && lane < 8) {
        g_top_idx[lane] = s_idx[lane];
        g_top_w[lane]   = s_w[lane];
    }

    uint j = tgid.x * 4 + sg;
    uint k = tgid.y;
    int  e = s_idx[k];

    uint is_up = lane >> 4;
    uint slane = lane & 15u;
    uint row   = 2 * j + is_up;

    size_t row_off = (size_t(e) * 2304 + row) * 144;
    device const uint2* wp = w13_q + row_off;
    device const uchar* sp = w13_s + row_off;

    float acc = 0.0f;
    for (uint b = slane; b < 144; b += 16) {
        acc += dot16_nvfp4(wp[b], sp[b], X + b * 16);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    float up_val = simd_shuffle(acc, 16);
    if (lane == 0) {
        float gs = w13_gs[e];
        float g = bf16_to_f32(f32_to_bf16(acc * gs));
        float u = bf16_to_f32(f32_to_bf16(up_val * gs));
        float g_cap = metal::precise::tanh(g / 4.0f) * 4.0f;
        float u_cap = metal::precise::tanh(u / 25.0f) * 25.0f;
        act_out[size_t(k) * 1152 + j] = f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap);
    }
}

// 18b) 1152-TG NVFP4 w13 + Zero-Exp Pre-Scored Top-8 with 128-bit uint4 weight loads (8 lanes/row, 9 uint4/lane EXACT!)
// Grid: (1152 / 8 = 144, 8, 1) = 1152 TGs, TG: 128 threads, ZERO x_tg!
kernel void moe_w13_nvfp4_fast_1152_u4(
    device const ushort* X           [[buffer(0)]], // [2304] BF16
    device const float*  r_scores    [[buffer(1)]], // [256] FP32
    device int*          g_top_idx   [[buffer(2)]], // [8] int32
    device float*        g_top_w     [[buffer(3)]], // [8] FP32
    device const uint4*  w13_q       [[buffer(4)]], // [128, 2304, 72] uint4
    device const uchar2* w13_s       [[buffer(5)]], // [128, 2304, 72] uchar2
    device const float*  w13_gs      [[buffer(6)]], // [128] FP32
    device ushort*       act_out     [[buffer(7)]], // [8, 1152] BF16
    constant float&      route_scale [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int   s_idx[8];
    threadgroup float s_w[8];
    if (sg == 0) {
        select_top8_prescored_warp(r_scores, route_scale, lane, s_idx, s_w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgid.x == 0 && tgid.y == 0 && sg == 0 && lane < 8) {
        g_top_idx[lane] = s_idx[lane];
        g_top_w[lane]   = s_w[lane];
    }

    uint pair_in_sg = lane >> 4;        // 0 or 1
    uint is_up      = (lane >> 3) & 1u; // 0=gate, 1=up
    uint slane      = lane & 7u;        // 0..7 (9 uint4 loads EXACT!)
    uint j          = (tgid.x * 4 + sg) * 2 + pair_in_sg;
    uint k          = tgid.y;
    int  e          = s_idx[k];
    uint row        = 2 * j + is_up;

    size_t row_off = (size_t(e) * 2304 + row) * 72;
    device const uint4*  wp = w13_q + row_off;
    device const uchar2* sp = w13_s + row_off;

    float acc = 0.0f;
    for (uint b2 = slane; b2 < 72; b2 += 8) {
        uint4  w16 = wp[b2];
        uchar2 sc  = sp[b2];
        acc += dot16_nvfp4(uint2(w16.x, w16.y), sc.x, X + b2 * 32 + 0);
        acc += dot16_nvfp4(uint2(w16.z, w16.w), sc.y, X + b2 * 32 + 16);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    float up_val = simd_shuffle_xor(acc, 8);
    if (is_up == 0 && slane == 0) {
        float gs = w13_gs[e];
        float g = bf16_to_f32(f32_to_bf16(acc * gs));
        float u = bf16_to_f32(f32_to_bf16(up_val * gs));
        float g_cap = metal::precise::tanh(g / 4.0f) * 4.0f;
        float u_cap = metal::precise::tanh(u / 25.0f) * 25.0f;
        act_out[size_t(k) * 1152 + j] = f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap);
    }
}

// 18c) MXFP8 w13 + Zero-Exp Pre-Scored Top-8!
// Grid: (1152 / 8 = 144, 8, 1) = 1152 TGs, TG: 128 threads.
kernel void moe_w13_mxfp8_fast_prescored(
    device const ushort* X           [[buffer(0)]],
    device const float*  r_scores    [[buffer(1)]],
    device int*          g_top_idx   [[buffer(2)]],
    device float*        g_top_w     [[buffer(3)]],
    device const uchar*  w13_q       [[buffer(4)]],
    device const uchar*  w13_s       [[buffer(5)]],
    device ushort*       act_out     [[buffer(6)]],
    constant float&      route_scale [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int   s_idx[8];
    threadgroup float s_w[8];
    if (sg == 0) {
        select_top8_prescored_warp(r_scores, route_scale, lane, s_idx, s_w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgid.x == 0 && tgid.y == 0 && sg == 0 && lane < 8) {
        g_top_idx[lane] = s_idx[lane];
        g_top_w[lane]   = s_w[lane];
    }

    uint pair_in_sg = lane >> 4;
    uint is_up      = (lane >> 3) & 1u;
    uint slane      = lane & 7u;
    uint j          = (tgid.x * 4 + sg) * 2 + pair_in_sg;
    uint k          = tgid.y;
    int  e          = s_idx[k];
    uint row        = 2 * j + is_up;

    device const uchar* wp = w13_q + (size_t(e) * 2304 + row) * 2304;
    device const uchar* sp = w13_s + (size_t(e) * 2304 + row) * 72;

    float acc = 0.0f;
    for (uint b = slane; b < 72; b += 8) {
        acc += dot32_mxfp8(wp + b * 32, sp[b], X + b * 32);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    float up_val = simd_shuffle_xor(acc, 8);
    if (is_up == 0 && slane == 0) {
        float g = bf16_to_f32(f32_to_bf16(acc));
        float u = bf16_to_f32(f32_to_bf16(up_val));
        float g_cap = metal::precise::tanh(g / 4.0f) * 4.0f;
        float u_cap = metal::precise::tanh(u / 25.0f) * 25.0f;
        act_out[size_t(k) * 1152 + j] = f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap);
    }
}

// 18d) 288-thread Register-Resident Super Attn Entry (ZERO h_norm[2304] TG mem, ZERO loop!)
// Grid: (1, 1, 1), TG: 288 threads (9 simdgroups; 288 * 8 = 2304 EXACT!)
kernel void super_attn_entry_nomessage_288(
    device const bf8*    h_in      [[buffer(0)]],
    device float*        blocks    [[buffer(1)]],
    device const float*  queries   [[buffer(2)]],
    device const bf8*    w_norm0   [[buffer(3)]],
    device const bf8*    w_norm1   [[buffer(4)]],
    device const bf8*    w_norm2   [[buffer(5)]],
    device bf8*          out0      [[buffer(6)]],
    device bf8*          out1      [[buffer(7)]],
    device bf8*          out2      [[buffer(8)]],
    constant SuperEntryParams& p   [[buffer(9)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..287
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]  // 0..8
) {
    threadgroup float sbuf[16][9];
    bf8 hb = h_in[tid];
    float4 hlo = float4(hb.lo);
    float4 hhi = float4(hb.hi);

    float ss = simd_sum(dot(hlo, hlo) + dot(hhi, hhi));
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = sbuf[0][0] + sbuf[0][1] + sbuf[0][2] + sbuf[0][3] + sbuf[0][4]
                + sbuf[0][5] + sbuf[0][6] + sbuf[0][7] + sbuf[0][8];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = sbuf[0][0];

    float4 nlo = hlo * inv_h;
    float4 nhi = hhi * inv_h;
    if (p.save_block) {
        device float4* bdst = (device float4*)(blocks + size_t(p.K) * p.block_stride_rows * 2304);
        bdst[tid * 2 + 0] = nlo;
        bdst[tid * 2 + 1] = nhi;
    }

    if (p.K == 0) {
        bf8 wb = w_norm0[tid];
        bf8 res;
        res.lo = bfloat4(float4(bfloat4(nlo)) * float4(wb.lo));
        res.hi = bfloat4(float4(bfloat4(nhi)) * float4(wb.hi));
        out0[tid] = res;
        return;
    }

    uint K = p.K;
    uint N = K + 1;
    uint Q = p.Q;
    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + size_t(b) * p.block_stride_rows * 2304);
        blo[b] = bp[tid * 2 + 0];
        bhi[b] = bp[tid * 2 + 1];
    }

    for (uint j = 0; j < Q; ++j) {
        device const float4* qp = (device const float4*)(queries + size_t(j) * 2304);
        float4 qlo = qp[tid * 2 + 0];
        float4 qhi = qp[tid * 2 + 1];
        for (uint b = 0; b < K; ++b) {
            float d = simd_sum(dot(blo[b], qlo) + dot(bhi[b], qhi));
            if (lane == 0) sbuf[b * Q + j][sg] = d;
        }
        float dn = simd_sum(dot(nlo, qlo) + dot(nhi, qhi));
        if (lane == 0) sbuf[K * Q + j][sg] = dn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[15];
    for (uint idx = 0; idx < N * Q; ++idx) {
        float t = sbuf[idx][0] + sbuf[idx][1] + sbuf[idx][2] + sbuf[idx][3] + sbuf[idx][4]
                + sbuf[idx][5] + sbuf[idx][6] + sbuf[idx][7] + sbuf[idx][8];
        w[idx] = t * p.scale;
    }
    for (uint j = 0; j < Q; ++j) {
        float mx = -INFINITY;
        for (uint b = 0; b < N; ++b) mx = max(mx, w[b * Q + j]);
        float z = 0.0f;
        for (uint b = 0; b < N; ++b) {
            w[b * Q + j] = metal::exp(w[b * Q + j] - mx);
            z += w[b * Q + j];
        }
        for (uint b = 0; b < N; ++b) w[b * Q + j] /= z;
    }

    for (uint j = 0; j < Q; ++j) {
        float4 olo = w[K * Q + j] * nlo;
        float4 ohi = w[K * Q + j] * nhi;
        for (uint b = 0; b < K; ++b) {
            olo += w[b * Q + j] * blo[b];
            ohi += w[b * Q + j] * bhi[b];
        }
        float sj = simd_sum(dot(olo, olo) + dot(ohi, ohi));
        if (lane == 0) sbuf[0][sg] = sj;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = sbuf[0][0] + sbuf[0][1] + sbuf[0][2] + sbuf[0][3] + sbuf[0][4]
                    + sbuf[0][5] + sbuf[0][6] + sbuf[0][7] + sbuf[0][8];
            sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_j = sbuf[0][0];

        bf8 wb = (j == 0 ? w_norm0 : (j == 1 ? w_norm1 : w_norm2))[tid];
        bf8 res;
        res.lo = bfloat4((olo * inv_j) * float4(wb.lo));
        res.hi = bfloat4((ohi * inv_j) * float4(wb.hi));
        (j == 0 ? out0 : (j == 1 ? out1 : out2))[tid] = res;
        if (j + 1 < Q) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 18e) 288-thread Register-Resident Super MLP Entry (ZERO h_norm[2304] TG mem, ZERO loop!)
kernel void super_mlp_entry_nomessage_288(
    device const float* res_f32  [[buffer(0)]],
    device const bf8*   h_bf16   [[buffer(1)]],
    device const float* blocks   [[buffer(2)]],
    device const float* query    [[buffer(3)]],
    device const bf8*   w_norm   [[buffer(4)]],
    device bf8*         out      [[buffer(5)]],
    constant SuperEntryParams& p [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..287
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]  // 0..8
) {
    threadgroup float sbuf[8][9];
    float4 rlo, rhi;
    if (p.save_block == 2) {
        bf8 hb = h_bf16[tid];
        rlo = float4(hb.lo); rhi = float4(hb.hi);
    } else {
        device const float4* r4 = (device const float4*)res_f32;
        rlo = r4[tid * 2 + 0]; rhi = r4[tid * 2 + 1];
    }

    float ss = simd_sum(dot(rlo, rlo) + dot(rhi, rhi));
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = sbuf[0][0] + sbuf[0][1] + sbuf[0][2] + sbuf[0][3] + sbuf[0][4]
                + sbuf[0][5] + sbuf[0][6] + sbuf[0][7] + sbuf[0][8];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = sbuf[0][0];

    float4 nlo = rlo * inv_r;
    float4 nhi = rhi * inv_r;

    uint K = p.K;
    uint N = K + 1;
    device const float4* q4 = (device const float4*)query;
    float4 qlo = q4[tid * 2 + 0];
    float4 qhi = q4[tid * 2 + 1];

    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + size_t(b) * p.block_stride_rows * 2304);
        blo[b] = bp[tid * 2 + 0];
        bhi[b] = bp[tid * 2 + 1];
        float d = simd_sum(dot(blo[b], qlo) + dot(bhi[b], qhi));
        if (lane == 0) sbuf[b][sg] = d;
    }
    {
        float dn = simd_sum(dot(nlo, qlo) + dot(nhi, qhi));
        if (lane == 0) sbuf[K][sg] = dn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[5];
    float mx = -INFINITY;
    for (uint b = 0; b < N; ++b) {
        float t = sbuf[b][0] + sbuf[b][1] + sbuf[b][2] + sbuf[b][3] + sbuf[b][4]
                + sbuf[b][5] + sbuf[b][6] + sbuf[b][7] + sbuf[b][8];
        w[b] = t * p.scale;
        mx = max(mx, w[b]);
    }
    float z = 0.0f;
    for (uint b = 0; b < N; ++b) {
        w[b] = metal::exp(w[b] - mx);
        z += w[b];
    }
    for (uint b = 0; b < N; ++b) w[b] /= z;

    float4 olo = w[K] * nlo;
    float4 ohi = w[K] * nhi;
    for (uint b = 0; b < K; ++b) {
        olo += w[b] * blo[b];
        ohi += w[b] * bhi[b];
    }
    float sy = simd_sum(dot(olo, olo) + dot(ohi, ohi));
    if (lane == 0) sbuf[0][sg] = sy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = sbuf[0][0] + sbuf[0][1] + sbuf[0][2] + sbuf[0][3] + sbuf[0][4]
                + sbuf[0][5] + sbuf[0][6] + sbuf[0][7] + sbuf[0][8];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_y = sbuf[0][0];

    bf8 wb = w_norm[tid];
    bf8 res;
    res.lo = bfloat4((olo * inv_y) * float4(wb.lo));
    res.hi = bfloat4((ohi * inv_y) * float4(wb.hi));
    out[tid] = res;
}

// 18f) 288-thread Register-Resident Super Msg Attn Entry (ZERO h_norm[2304] TG mem, ZERO loops!)
// Grid: (1, 1, 1), TG: 288 threads (9 simdgroups; 288 * 8 = 2304 EXACT!)
kernel void super_msg_attn_entry_288(
    device const bf8*    h_in           [[buffer(0)]], // [288] bf8
    device float*        blocks         [[buffer(1)]], // [4, max_chunk, 2304] FP32
    device const float*  attn_res_q     [[buffer(2)]], // [Q, 2304] FP32
    device const float*  msg_bank_block [[buffer(3)]], // [2304] FP32
    device const float*  msg_bank_part  [[buffer(4)]], // [2304] FP32
    device const float*  msg_q          [[buffer(5)]], // [4, 2304] FP32
    device float*        attn_in_out    [[buffer(6)]], // [Q, 2304] FP32
    device float*        messages_out   [[buffer(7)]], // [4, 2304] FP32
    device bf8*          cat_3x_out     [[buffer(8)]], // [3, 576] bf8
    constant SuperEntryParams& p        [[buffer(9)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..287
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]  // 0..8
) {
    threadgroup float sbuf[24][9];

    bf8 hb = h_in[tid];
    float4 hlo = float4(hb.lo);
    float4 hhi = float4(hb.hi);

    float ss = simd_sum(dot(hlo, hlo) + dot(hhi, hhi));
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = sbuf[0][0] + sbuf[0][1] + sbuf[0][2] + sbuf[0][3] + sbuf[0][4]
                + sbuf[0][5] + sbuf[0][6] + sbuf[0][7] + sbuf[0][8];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = sbuf[0][0];

    float4 nlo = hlo * inv_h;
    float4 nhi = hhi * inv_h;
    if (p.save_block) {
        device float4* bdst = (device float4*)(blocks + size_t(p.K) * p.block_stride_rows * 2304);
        bdst[tid * 2 + 0] = nlo;
        bdst[tid * 2 + 1] = nhi;
    }

    uint K = p.K;
    uint N = K + 1;
    uint Q = p.Q;
    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + size_t(b) * p.block_stride_rows * 2304);
        blo[b] = bp[tid * 2 + 0];
        bhi[b] = bp[tid * 2 + 1];
    }
    for (uint j = 0; j < Q; ++j) {
        device const float4* qp = (device const float4*)(attn_res_q + size_t(j) * 2304);
        float4 qlo = qp[tid * 2 + 0];
        float4 qhi = qp[tid * 2 + 1];
        for (uint b = 0; b < K; ++b) {
            float d = simd_sum(dot(blo[b], qlo) + dot(bhi[b], qhi));
            if (lane == 0) sbuf[b * Q + j][sg] = d;
        }
        float dn = simd_sum(dot(nlo, qlo) + dot(nhi, qhi));
        if (lane == 0) sbuf[K * Q + j][sg] = dn;
    }

    device const float4* mbb4 = (device const float4*)msg_bank_block;
    device const float4* mbp4 = (device const float4*)msg_bank_part;
    float4 mb0_lo = mbb4[tid * 2 + 0], mb0_hi = mbb4[tid * 2 + 1];
    float4 mb1_lo = mbp4[tid * 2 + 0], mb1_hi = mbp4[tid * 2 + 1];
    for (uint j = 0; j < 4; ++j) {
        device const float4* mqp = (device const float4*)(msg_q + size_t(j) * 2304);
        float4 mq_lo = mqp[tid * 2 + 0], mq_hi = mqp[tid * 2 + 1];
        float d0 = simd_sum(dot(mb0_lo, mq_lo) + dot(mb0_hi, mq_hi));
        float d1 = simd_sum(dot(mb1_lo, mq_lo) + dot(mb1_hi, mq_hi));
        if (lane == 0) {
            sbuf[15 + 0 * 4 + j][sg] = d0;
            sbuf[15 + 1 * 4 + j][sg] = d1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float wa[15];
    for (uint idx = 0; idx < N * Q; ++idx) {
        float t = sbuf[idx][0] + sbuf[idx][1] + sbuf[idx][2] + sbuf[idx][3] + sbuf[idx][4]
                + sbuf[idx][5] + sbuf[idx][6] + sbuf[idx][7] + sbuf[idx][8];
        wa[idx] = t * p.scale;
    }
    for (uint j = 0; j < Q; ++j) {
        float mx = -INFINITY;
        for (uint b = 0; b < N; ++b) mx = max(mx, wa[b * Q + j]);
        float z = 0.0f;
        for (uint b = 0; b < N; ++b) { wa[b * Q + j] = metal::exp(wa[b * Q + j] - mx); z += wa[b * Q + j]; }
        for (uint b = 0; b < N; ++b) wa[b * Q + j] /= z;
    }

    float wm[8];
    for (uint j = 0; j < 4; ++j) {
        float t0 = sbuf[15 + j][0] + sbuf[15 + j][1] + sbuf[15 + j][2] + sbuf[15 + j][3] + sbuf[15 + j][4]
                 + sbuf[15 + j][5] + sbuf[15 + j][6] + sbuf[15 + j][7] + sbuf[15 + j][8];
        float t1 = sbuf[19 + j][0] + sbuf[19 + j][1] + sbuf[19 + j][2] + sbuf[19 + j][3] + sbuf[19 + j][4]
                 + sbuf[19 + j][5] + sbuf[19 + j][6] + sbuf[19 + j][7] + sbuf[19 + j][8];
        t0 *= p.scale; t1 *= p.scale;
        float mx = max(t0, t1);
        float e0 = metal::exp(t0 - mx), e1 = metal::exp(t1 - mx);
        float invz = 1.0f / (e0 + e1);
        wm[0 * 4 + j] = e0 * invz;
        wm[1 * 4 + j] = e1 * invz;
    }

    float4 xlo[3], xhi[3];
    for (uint j = 0; j < Q; ++j) {
        float4 olo = wa[K * Q + j] * nlo;
        float4 ohi = wa[K * Q + j] * nhi;
        for (uint b = 0; b < K; ++b) {
            olo += wa[b * Q + j] * blo[b];
            ohi += wa[b * Q + j] * bhi[b];
        }
        xlo[j] = olo; xhi[j] = ohi;
        device float4* dst = (device float4*)(attn_in_out + size_t(j) * 2304);
        dst[tid * 2 + 0] = olo;
        dst[tid * 2 + 1] = ohi;
        float sx = simd_sum(dot(olo, olo) + dot(ohi, ohi));
        if (lane == 0) sbuf[j][sg] = sx;
    }

    float4 mlo[3], mhi[3];
    for (uint g = 0; g < 4; ++g) {
        float4 mo_lo = wm[0 * 4 + g] * mb0_lo + wm[1 * 4 + g] * mb1_lo;
        float4 mo_hi = wm[0 * 4 + g] * mb0_hi + wm[1 * 4 + g] * mb1_hi;
        device float4* dst = (device float4*)(messages_out + size_t(g) * 2304);
        dst[tid * 2 + 0] = mo_lo;
        dst[tid * 2 + 1] = mo_hi;
        if (g < 3) {
            mlo[g] = mo_lo; mhi[g] = mo_hi;
            float sm = simd_sum(dot(mo_lo, mo_lo) + dot(mo_hi, mo_hi));
            if (lane == 0) sbuf[3 + g][sg] = sm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invx[3], invm[3];
    for (uint j = 0; j < Q; ++j) {
        float t = sbuf[j][0] + sbuf[j][1] + sbuf[j][2] + sbuf[j][3] + sbuf[j][4]
                + sbuf[j][5] + sbuf[j][6] + sbuf[j][7] + sbuf[j][8];
        invx[j] = 1.0f / metal::precise::sqrt(t / 2304.0f + p.eps);
    }
    if (Q == 1) { invx[1] = invx[0]; invx[2] = invx[0]; }
    for (uint g = 0; g < 3; ++g) {
        float t = sbuf[3 + g][0] + sbuf[3 + g][1] + sbuf[3 + g][2] + sbuf[3 + g][3] + sbuf[3 + g][4]
                + sbuf[3 + g][5] + sbuf[3 + g][6] + sbuf[3 + g][7] + sbuf[3 + g][8];
        invm[g] = 1.0f / metal::precise::sqrt(t / 2304.0f + p.eps);
    }

    for (uint g = 0; g < 3; ++g) {
        uint xj = (Q == 1) ? 0 : g;
        bf8 cx, cm;
        cx.lo = bfloat4(xlo[xj] * invx[g]); cx.hi = bfloat4(xhi[xj] * invx[g]);
        cm.lo = bfloat4(mlo[g]  * invm[g]); cm.hi = bfloat4(mhi[g]  * invm[g]);
        cat_3x_out[size_t(g) * 576 + tid]       = cx;
        cat_3x_out[size_t(g) * 576 + 288 + tid] = cm;
    }
}

// 18g) 288-thread Register-Resident Super MLP Entry Msg Prep (ZERO h_norm[2304] TG mem, ZERO loops!)
kernel void super_mlp_entry_msg_prep_288(
    device const float* res_f32    [[buffer(0)]],
    device const float* blocks     [[buffer(1)]],
    device const float* query      [[buffer(2)]],
    device const float* messages   [[buffer(3)]], // uses slice 3!
    device float*       mlp_in_out [[buffer(4)]],
    device bf8*         cat_out    [[buffer(5)]], // [576] bf8
    constant SuperEntryParams& p   [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..287
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]  // 0..8
) {
    threadgroup float sbuf[8][9];
    device const float4* r4 = (device const float4*)res_f32;
    float4 rlo = r4[tid * 2 + 0], rhi = r4[tid * 2 + 1];

    float ss = simd_sum(dot(rlo, rlo) + dot(rhi, rhi));
    if (lane == 0) sbuf[0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = sbuf[0][0] + sbuf[0][1] + sbuf[0][2] + sbuf[0][3] + sbuf[0][4]
                + sbuf[0][5] + sbuf[0][6] + sbuf[0][7] + sbuf[0][8];
        sbuf[0][0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = sbuf[0][0];

    float4 nlo = rlo * inv_r, nhi = rhi * inv_r;
    uint K = p.K;
    uint N = K + 1;
    device const float4* q4 = (device const float4*)query;
    float4 qlo = q4[tid * 2 + 0], qhi = q4[tid * 2 + 1];

    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + size_t(b) * p.block_stride_rows * 2304);
        blo[b] = bp[tid * 2 + 0]; bhi[b] = bp[tid * 2 + 1];
        float d = simd_sum(dot(blo[b], qlo) + dot(bhi[b], qhi));
        if (lane == 0) sbuf[b][sg] = d;
    }
    {
        float dn = simd_sum(dot(nlo, qlo) + dot(nhi, qhi));
        if (lane == 0) sbuf[K][sg] = dn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[5];
    float mx = -INFINITY;
    for (uint b = 0; b < N; ++b) {
        float t = sbuf[b][0] + sbuf[b][1] + sbuf[b][2] + sbuf[b][3] + sbuf[b][4]
                + sbuf[b][5] + sbuf[b][6] + sbuf[b][7] + sbuf[b][8];
        w[b] = t * p.scale;
        mx = max(mx, w[b]);
    }
    float z = 0.0f;
    for (uint b = 0; b < N; ++b) { w[b] = metal::exp(w[b] - mx); z += w[b]; }
    for (uint b = 0; b < N; ++b) w[b] /= z;

    float4 olo = w[K] * nlo, ohi = w[K] * nhi;
    for (uint b = 0; b < K; ++b) {
        olo += w[b] * blo[b];
        ohi += w[b] * bhi[b];
    }
    device float4* m4 = (device float4*)mlp_in_out;
    m4[tid * 2 + 0] = olo; m4[tid * 2 + 1] = ohi;

    device const float4* msg3 = (device const float4*)(messages + 3 * 2304);
    float4 mlo = msg3[tid * 2 + 0], mhi = msg3[tid * 2 + 1];

    float ssx = simd_sum(dot(olo, olo) + dot(ohi, ohi));
    float ssm = simd_sum(dot(mlo, mlo) + dot(mhi, mhi));
    if (lane == 0) { sbuf[0][sg] = ssx; sbuf[1][sg] = ssm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tx = sbuf[0][0] + sbuf[0][1] + sbuf[0][2] + sbuf[0][3] + sbuf[0][4]
                 + sbuf[0][5] + sbuf[0][6] + sbuf[0][7] + sbuf[0][8];
        float tm = sbuf[1][0] + sbuf[1][1] + sbuf[1][2] + sbuf[1][3] + sbuf[1][4]
                 + sbuf[1][5] + sbuf[1][6] + sbuf[1][7] + sbuf[1][8];
        sbuf[0][0] = 1.0f / metal::precise::sqrt(tx / 2304.0f + p.eps);
        sbuf[1][0] = 1.0f / metal::precise::sqrt(tm / 2304.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invx = sbuf[0][0], invm = sbuf[1][0];

    bf8 cx, cm;
    cx.lo = bfloat4(olo * invx); cx.hi = bfloat4(ohi * invx);
    cm.lo = bfloat4(mlo * invm); cm.hi = bfloat4(mhi * invm);
    cat_out[tid]       = cx;
    cat_out[288 + tid] = cm;
}

// 18h) 288-TG Expert-Parallel 128-bit uint4 NVFP4 w2 (8 rows/TG, 4 lanes/row -> 9 EXACT uint4 loads/lane!)
// Grid: (2304 / 8 = 288, 1, 1), TG: 256 threads = 8 simdgroups = 1 SIMDGROUP PER EXPERT!
kernel void moe_w2_nvfp4_u4_sconv(
    device const ushort* act_in     [[buffer(0)]],
    device const int*    top_idx    [[buffer(1)]],
    device const float*  top_w      [[buffer(2)]],
    device const uint4*  w2_q       [[buffer(3)]], // [128, 2304, 36] uint4
    device const uchar2* w2_s       [[buffer(4)]], // [128, 2304, 36] uchar2
    device const float*  w2_gs      [[buffer(5)]],
    device const ushort* conv_w     [[buffer(6)]],
    device ushort*       conv_state [[buffer(7)]],
    device const float*  res_f32    [[buffer(8)]],
    device ushort*       h_out      [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],    // 0..287
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]   // 0..7 = expert slot k!
) {
    uint sub   = lane >> 2; // 0..7 (8 output rows per TG)
    uint slane = lane & 3u; // 0..3 (4 lanes/row -> 36 / 4 = 9 EXACT uint4 loads!)
    uint d     = tgid * 8 + sub;
    uint k     = sg;

    int   e  = top_idx[k];
    float rw = top_w[k];
    size_t row_off = (size_t(e) * 2304 + d) * 36;
    device const uint4*  wp = w2_q + row_off;
    device const uchar2* sp = w2_s + row_off;
    device const ushort* ap = act_in + size_t(k) * 1152;

    float acc = 0.0f;
    for (uint b2 = slane; b2 < 36; b2 += 4) {
        uint4  w16 = wp[b2];
        uchar2 sc  = sp[b2];
        acc += dot16_nvfp4(uint2(w16.x, w16.y), sc.x, ap + b2 * 32 + 0);
        acc += dot16_nvfp4(uint2(w16.z, w16.w), sc.y, ap + b2 * 32 + 16);
    }
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    threadgroup float s_out[8][8]; // 256 bytes!
    if (slane == 0) {
        float exp_out = bf16_to_f32(f32_to_bf16(acc * w2_gs[e]));
        s_out[k][sub] = exp_out * rw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        uint dout = tgid * 8 + tid;
        float final_acc = s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid]
                        + s_out[4][tid] + s_out[5][tid] + s_out[6][tid] + s_out[7][tid];
        constexpr float sqrt5 = 2.2360679774997898f;
        float x = bf16_to_f32(f32_to_bf16(final_acc));
        ushort4 cw = *(device const ushort4*)(conv_w + dout * 4);
        float s0 = bf16_to_f32(conv_state[0 * 2304 + dout]);
        float s1 = bf16_to_f32(conv_state[1 * 2304 + dout]);
        float s2 = bf16_to_f32(conv_state[2 * 2304 + dout]);
        float cv = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(cw.x) * s0 + bf16_to_f32(cw.y) * s1 + bf16_to_f32(cw.z) * s2 + bf16_to_f32(cw.w) * x
        ));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5))) + res_f32[dout];
        conv_state[0 * 2304 + dout] = f32_to_bf16(s1);
        conv_state[1 * 2304 + dout] = f32_to_bf16(s2);
        conv_state[2 * 2304 + dout] = f32_to_bf16(x);
        h_out[dout] = f32_to_bf16(out_val);
    }
}




