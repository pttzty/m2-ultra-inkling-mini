// ============================================================================
// DFlash 2 Native Metal Drafter for thinkingmachines/Inkling-2-Mini
//   Model: incoai/Inkling-2-Mini-DFlash2 (5-layer SWA-2048 Bidirectional
//          Block-8 Diffusion Transformer + 2-tap Grouped Dynamic Causal Convs
//          + Raw-Unary Top-16 LM Head + Rank-256 Candidate Path Selector)
//   All 5 layers + ctx KV update + LM head + selector run in 1 Command Buffer!
// ============================================================================

struct DFlash2GemmParams {
    uint T; // 1..8
    uint N; // multiple of 8
    uint K; // multiple of 256 (k8 multiple of 32)
};

struct DFlash2CtxKvParams {
    uint  T;
    uint  kv_offset;
    uint  kv_cap; // 2048
    float eps;
};

struct DFlash2AttnParams {
    uint  kv_len;     // persistent context length (dflash2_caches[i].kv_pos)
    uint  kv_cap;     // 2048
    uint  window;     // 2048
    uint  num_splits; // 1 or 2
    float scale;      // 1 / sqrt(128)
};

struct DFlash2LmParams {
    uint V;         // 200058 (unpadded_vocab_size)
    uint count;     // 1..7
    uint slice_len; // 200 (1001 active slices * 200 >= 200058, 25 blocks = 5*5)
    uint num_slices;// 1001
};

struct DFlash2SelectParams {
    uint  count;    // 1..7
    float softcap;  // 30.0 (selector_softcap_mode = "after_correction")
};

// ----------------------------------------------------------------------------
// 1. Generalized 4-Warp Intra-TG Split-K FP16-MMA GEMM for 1 <= T <= 8
//    Y[0..T-1, 0..N-1] = X[0..T-1, 0..K-1] @ W[0..N-1, 0..K-1]^T
//    Used for fc(9216->2304), ctx_kv(2304->2048), conv_kp(2304->576),
//    qkv(2304->6144), o_proj(4096->2304), down_proj(6912->2304), h_proj(2304->256).
//    Grid: (N / 8, 1, 1), TG: 128
// ----------------------------------------------------------------------------
kernel void dflash2_gemm_t8(
    device const bf8*          X     [[buffer(0)]], // [T, K/8] bf8
    device const bf8*          W     [[buffer(1)]], // [N, K/8] bf8
    device ushort*             Y_out [[buffer(2)]], // [T, N] BF16
    constant DFlash2GemmParams& p    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint row_base = tgid * 8u;
    if (row_base >= p.N) return;
    constexpr uint LDX = 12u;
    constexpr uint LDW = 68u;
    uint k8 = p.K >> 3;

    uint r4 = lane >> 3;      // 0..3
    uint q8 = lane & 7u;      // 0..7 (8 bf8 = 64 bf16 = 128B full cache line!)
    uint xk8 = q8 * 8u;

    uint xr0 = min(r4, p.T - 1u);
    uint xr1 = min(r4 + 4u, p.T - 1u);
    device const bf8* wp0 = W + size_t(row_base + r4) * k8;
    device const bf8* wp1 = W + size_t(row_base + r4 + 4u) * k8;
    device const bf8* xp0 = X + size_t(xr0) * k8;
    device const bf8* xp1 = X + size_t(xr1) * k8;

    threadgroup half Xs[4][64 * LDX];
    threadgroup half Ws[4][8 * LDW];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_start = sg * 8u;
    if (k_start < k8) {
        bf8 xb0_cur = xp0[k_start + q8];
        bf8 xb1_cur = xp1[k_start + q8];
        bf8 wb0_cur = wp0[k_start + q8];
        bf8 wb1_cur = wp1[k_start + q8];

        for (uint k0 = k_start; k0 < k8; k0 += 32u) {
            half4 x0l = half4(xb0_cur.lo), x0h = half4(xb0_cur.hi);
            half4 x1l = half4(xb1_cur.lo), x1h = half4(xb1_cur.hi);
            Xs[sg][(xk8 + 0u) * LDX + r4]      = x0l.x; Xs[sg][(xk8 + 0u) * LDX + r4 + 4u] = x1l.x;
            Xs[sg][(xk8 + 1u) * LDX + r4]      = x0l.y; Xs[sg][(xk8 + 1u) * LDX + r4 + 4u] = x1l.y;
            Xs[sg][(xk8 + 2u) * LDX + r4]      = x0l.z; Xs[sg][(xk8 + 2u) * LDX + r4 + 4u] = x1l.z;
            Xs[sg][(xk8 + 3u) * LDX + r4]      = x0l.w; Xs[sg][(xk8 + 3u) * LDX + r4 + 4u] = x1l.w;
            Xs[sg][(xk8 + 4u) * LDX + r4]      = x0h.x; Xs[sg][(xk8 + 4u) * LDX + r4 + 4u] = x1h.x;
            Xs[sg][(xk8 + 5u) * LDX + r4]      = x0h.y; Xs[sg][(xk8 + 5u) * LDX + r4 + 4u] = x1h.y;
            Xs[sg][(xk8 + 6u) * LDX + r4]      = x0h.z; Xs[sg][(xk8 + 6u) * LDX + r4 + 4u] = x1h.z;
            Xs[sg][(xk8 + 7u) * LDX + r4]      = x0h.w; Xs[sg][(xk8 + 7u) * LDX + r4 + 4u] = x1h.w;

            *(threadgroup half4*)(&Ws[sg][(r4 + 0u) * LDW + q8 * 8u + 0u]) = half4(wb0_cur.lo);
            *(threadgroup half4*)(&Ws[sg][(r4 + 0u) * LDW + q8 * 8u + 4u]) = half4(wb0_cur.hi);
            *(threadgroup half4*)(&Ws[sg][(r4 + 4u) * LDW + q8 * 8u + 0u]) = half4(wb1_cur.lo);
            *(threadgroup half4*)(&Ws[sg][(r4 + 4u) * LDW + q8 * 8u + 4u]) = half4(wb1_cur.hi);

            if (k0 + 32u < k8) {
                xb0_cur = xp0[k0 + 32u + q8];
                xb1_cur = xp1[k0 + 32u + q8];
                wb0_cur = wp0[k0 + 32u + q8];
                wb1_cur = wp1[k0 + 32u + q8];
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 8u; ++kk) {
                simdgroup_half8x8 mW, mX;
                simdgroup_load(mW, &Ws[sg][kk * 8u], LDW);
                simdgroup_load(mX, &Xs[sg][(kk * 8u) * LDX], LDX);
                simdgroup_multiply_accumulate(acc, mW, mX, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* Cs_sg = (threadgroup float*)&Ws[sg][0];
    simdgroup_store(acc, Cs_sg, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint lr = tid >> 3; // 0..7
        uint m  = tid & 7u; // 0..7
        if (m < p.T) {
            float sum = ((threadgroup float*)&Ws[0][0])[tid]
                      + ((threadgroup float*)&Ws[1][0])[tid]
                      + ((threadgroup float*)&Ws[2][0])[tid]
                      + ((threadgroup float*)&Ws[3][0])[tid];
            Y_out[size_t(m) * p.N + (row_base + lr)] = f32_to_bf16(sum);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Context Hidden RMSNorm + Context K-Norm + Split-Half RoPE (theta = 10000!)
// ----------------------------------------------------------------------------

// RMSNorm(2304) for T context tokens: out[t] = rmsnorm(in[t], w_norm)
// Grid: (T, 1, 1), TG: 288
kernel void dflash2_rmsnorm_2304(
    device const bf8* x_in   [[buffer(0)]], // [T, 288] bf8
    device const bf8* w_norm [[buffer(1)]], // [288] bf8
    device bf8*       x_out  [[buffer(2)]], // [T, 288] bf8
    constant float&   eps    [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    bf8 xb = x_in[size_t(t) * 288u + tid];
    float4 xlo = float4(xb.lo), xhi = float4(xb.hi);
    float ss = simd_sum(dot(xlo, xlo) + dot(xhi, xhi));
    threadgroup float sbuf[9];
    if (lane == 0u) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                  + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    bf8 wn = w_norm[tid];
    bf8 res;
    res.lo = bfloat4((xlo * inv) * float4(wn.lo));
    res.hi = bfloat4((xhi * inv) * float4(wn.hi));
    x_out[size_t(t) * 288u + tid] = res;
}

// Applies k_norm (RMSNorm(128)) + Split-Half RoPE (theta = 10000.0) and writes K/V to 2048-slot ring cache!
// Grid: (8, T, 1), TG: 64
kernel void dflash2_ctx_knorm_rope_write(
    device const ushort*       kv_raw   [[buffer(0)]], // [T, 2048] BF16 (0..1023=K, 1024..2047=V)
    device const ushort*       k_norm_w [[buffer(1)]], // [128] BF16
    device ushort*             k_cache  [[buffer(2)]], // [8, 2048, 128] BF16
    device ushort*             v_cache  [[buffer(3)]], // [8, 2048, 128] BF16
    constant DFlash2CtxKvParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],       // x = kvh(0..7), y = t(0..T-1)
    uint  d    [[thread_index_in_threadgroup]],        // 0..63
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x, t = tgid.y;
    device const ushort* kr = kv_raw + size_t(t) * 2048u + h * 128u;
    device const ushort* vr = kv_raw + size_t(t) * 2048u + 1024u + h * 128u;

    float k0 = bf16_to_f32(kr[d]);
    float k1 = bf16_to_f32(kr[d + 64u]);
    float ss = simd_sum(k0 * k0 + k1 * k1);
    threadgroup float sbuf[2];
    if (lane == 0u) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt((sbuf[0] + sbuf[1]) * (1.0f / 128.0f) + p.eps);

    float x0 = bf16_to_f32(f32_to_bf16(k0 * inv * bf16_to_f32(k_norm_w[d])));
    float x1 = bf16_to_f32(f32_to_bf16(k1 * inv * bf16_to_f32(k_norm_w[d + 64u])));

    uint pos = p.kv_offset + t;
    // rope_theta = 10000.0 -> ln(10000.0) = 9.210340371976184
    float inv_freq = metal::exp(-float(2u * d) * (9.210340371976184f / 128.0f));
    float ang = float(pos) * inv_freq;
    float cs  = metal::cos(ang);
    float sn  = metal::sin(ang);

    float y0 = x0 * cs - x1 * sn;
    float y1 = x1 * cs + x0 * sn;

    uint slot = pos & (p.kv_cap - 1u);
    size_t dst = (size_t(h) * p.kv_cap + slot) * 128u;
    k_cache[dst + d]       = f32_to_bf16(y0);
    k_cache[dst + d + 64u] = f32_to_bf16(y1);
    v_cache[dst + d]       = vr[d];
    v_cache[dst + d + 64u] = vr[d + 64u];
}

// ----------------------------------------------------------------------------
// 3. Fused Block-8 Embed + Layer-0 Input RMSNorm, Dynamic Causal Convs,
//    RoPE (theta=10000), Bidirectional SWA-2048 GQA-4 Attention, SwiGLU MLP
// ----------------------------------------------------------------------------

struct DFlash2EmbedParams {
    int   anchor_tok;
    int   mask_tok;       // 200056
    uint  use_embed_norm; // 0 = raw w_embed (official DFlash2), 1 = rmsnorm(w_embed, w_embed_norm)
    float eps;
};

// Builds res_out[8, 2304] = embed([anchor, mask*7]) and norm_out[8, 2304] = rmsnorm(res_out, layer0_in_norm)!
// Grid: (8, 1, 1), TG: 288
kernel void dflash2_embed_and_in_norm_block8(
    device const bf8*           w_embed      [[buffer(0)]], // [V_pad, 288] bf8
    device const bf8*           w_embed_norm [[buffer(1)]], // [288] bf8
    device const bf8*           w_in_norm0   [[buffer(2)]], // [288] bf8
    device bf8*                 res_out      [[buffer(3)]], // [8, 288] bf8
    device bf8*                 norm_out     [[buffer(4)]], // [8, 288] bf8
    constant DFlash2EmbedParams& p           [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    int tok = (m == 0u) ? p.anchor_tok : p.mask_tok;
    bf8 eb = w_embed[size_t(tok) * 288u + tid];
    float4 xlo = float4(eb.lo), xhi = float4(eb.hi);

    threadgroup float sbuf[9];
    if (p.use_embed_norm != 0u) {
        float ss = simd_sum(dot(xlo, xlo) + dot(xhi, xhi));
        if (lane == 0u) sbuf[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                      + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
            sbuf[0] = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sbuf[0];
        bf8 we = w_embed_norm[tid];
        xlo = float4(bfloat4((xlo * inv) * float4(we.lo)));
        xhi = float4(bfloat4((xhi * inv) * float4(we.hi)));
    }

    bf8 r_out;
    r_out.lo = bfloat4(xlo);
    r_out.hi = bfloat4(xhi);
    res_out[size_t(m) * 288u + tid] = r_out;

    // Immediately compute layer-0 input_layernorm!
    float ss2 = simd_sum(dot(xlo, xlo) + dot(xhi, xhi));
    if (lane == 0u) sbuf[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                  + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = sbuf[0];
    bf8 wn = w_in_norm0[tid];
    bf8 n_out;
    n_out.lo = bfloat4((xlo * inv2) * float4(wn.lo));
    n_out.hi = bfloat4((xhi * inv2) * float4(wn.hi));
    norm_out[size_t(m) * 288u + tid] = n_out;
}

// 2-Tap Grouped Dynamic Causal Pre-Conv (group_size = 16, groups = 144, mode = 0)
// Grid: (8, 1, 1), TG: 288 (each thread handles 8 channels = exact half-group, so g = tid >> 1!)
kernel void dflash2_dyn_conv_pre(
    device const bf8*    x_in        [[buffer(0)]], // [8, 288] bf8
    device const ushort* dyn         [[buffer(1)]], // [8, 576] BF16 ([8, 2(mode), 2(off), 144(grp)])
    device const bf8*    base_kernel [[buffer(2)]], // [4, 288] bf8 ([2(mode), 2(off), 2304])
    device bf8*          x_out       [[buffer(3)]], // [8, 288] bf8
    uint m   [[threadgroup_position_in_grid]],      // 0..7
    uint tid [[thread_index_in_threadgroup]]        // 0..287
) {
    uint g = tid >> 1; // 0..143
    float d0 = bf16_to_f32(dyn[m * 576u + 0u * 144u + g]);
    bf8 b0   = base_kernel[0u * 288u + tid];
    bf8 x0   = x_in[m * 288u + tid];
    float4 olo = (float4(b0.lo) + d0) * float4(x0.lo);
    float4 ohi = (float4(b0.hi) + d0) * float4(x0.hi);
    if (m > 0u) {
        float d1 = bf16_to_f32(dyn[m * 576u + 1u * 144u + g]);
        bf8 b1   = base_kernel[1u * 288u + tid];
        bf8 x1   = x_in[(m - 1u) * 288u + tid];
        olo += (float4(b1.lo) + d1) * float4(x1.lo);
        ohi += (float4(b1.hi) + d1) * float4(x1.hi);
    }
    bf8 res;
    res.lo = bfloat4(olo);
    res.hi = bfloat4(ohi);
    x_out[m * 288u + tid] = res;
}

// FUSED: 2-Tap Grouped Dynamic Causal Post-Conv (mode = 1) + Residual Add + Next RMSNorm!
// Eliminates 10 separate residual-add + RMSNorm launches across the 5 layers!
// Grid: (8, 1, 1), TG: 288
kernel void dflash2_dyn_conv_post_add_rmsnorm(
    device const bf8*    sub_out     [[buffer(0)]], // [8, 288] bf8 (o_proj or down_proj output)
    device const ushort* dyn         [[buffer(1)]], // [8, 576] BF16 (mode=1 at offsets 288 & 432)
    device const bf8*    base_kernel [[buffer(2)]], // [4, 288] bf8 (mode=1 at offsets 2*288 & 3*288)
    device bf8*          residual    [[buffer(3)]], // [8, 288] bf8 (in/out)
    device const bf8*    w_next_norm [[buffer(4)]], // [288] bf8
    device bf8*          norm_out    [[buffer(5)]], // [8, 288] bf8
    constant float&      eps         [[buffer(6)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint g = tid >> 1;
    float d0 = bf16_to_f32(dyn[m * 576u + 2u * 144u + g]);
    bf8 b0   = base_kernel[2u * 288u + tid];
    bf8 x0   = sub_out[m * 288u + tid];
    float4 olo = (float4(b0.lo) + d0) * float4(x0.lo);
    float4 ohi = (float4(b0.hi) + d0) * float4(x0.hi);
    if (m > 0u) {
        float d1 = bf16_to_f32(dyn[m * 576u + 3u * 144u + g]);
        bf8 b1   = base_kernel[3u * 288u + tid];
        bf8 x1   = sub_out[(m - 1u) * 288u + tid];
        olo += (float4(b1.lo) + d1) * float4(x1.lo);
        ohi += (float4(b1.hi) + d1) * float4(x1.hi);
    }

    // Round post-conv to BF16 to match PyTorch/SGLang conv finish output, then residual add
    float4 clo = float4(bfloat4(olo));
    float4 chi = float4(bfloat4(ohi));
    bf8 rb = residual[m * 288u + tid];
    float4 slo = float4(rb.lo) + clo;
    float4 shi = float4(rb.hi) + chi;

    bf8 r_out;
    r_out.lo = bfloat4(slo);
    r_out.hi = bfloat4(shi);
    residual[m * 288u + tid] = r_out;

    // Next RMSNorm (post_attention_layernorm, next layer input_layernorm, or final norm!)
    float4 rlo = float4(r_out.lo);
    float4 rhi = float4(r_out.hi);
    float ss = simd_sum(dot(rlo, rlo) + dot(rhi, rhi));
    threadgroup float sbuf[9];
    if (lane == 0u) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                  + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];

    bf8 wn = w_next_norm[tid];
    bf8 n_out;
    n_out.lo = bfloat4((rlo * inv) * float4(wn.lo));
    n_out.hi = bfloat4((rhi * inv) * float4(wn.hi));
    norm_out[m * 288u + tid] = n_out;
}

// Q/K RMSNorm(128) + Split-Half RoPE (theta = 10000.0) for 32 Q heads + 8 K heads x 8 tokens!
// Grid: (40, 8, 1), TG: 64
kernel void dflash2_qk_norm_rope_block8(
    device const ushort* qkv_blk   [[buffer(0)]], // [8, 6144] BF16 (Q@0, K@4096, V@5120)
    device const ushort* q_norm_w  [[buffer(1)]], // [128] BF16
    device const ushort* k_norm_w  [[buffer(2)]], // [128] BF16
    device ushort*       q_out     [[buffer(3)]], // [8, 32, 128] BF16
    device ushort*       k_out     [[buffer(4)]], // [8, 8, 128] BF16
    constant uint&       kv_offset [[buffer(5)]],
    constant float&      eps       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  d    [[thread_index_in_threadgroup]], // 0..63
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint hx = tgid.x, m = tgid.y;
    bool is_k = (hx >= 32u);
    uint h = is_k ? (hx - 32u) : hx;
    device const ushort* src = qkv_blk + size_t(m) * 6144u + (is_k ? 4096u : 0u) + h * 128u;
    device const ushort* wn  = is_k ? k_norm_w : q_norm_w;

    float v0 = bf16_to_f32(src[d]);
    float v1 = bf16_to_f32(src[d + 64u]);
    float ss = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float sbuf[2];
    if (lane == 0u) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt((sbuf[0] + sbuf[1]) * (1.0f / 128.0f) + eps);

    float x0 = bf16_to_f32(f32_to_bf16(v0 * inv * bf16_to_f32(wn[d])));
    float x1 = bf16_to_f32(f32_to_bf16(v1 * inv * bf16_to_f32(wn[d + 64u])));

    uint pos = kv_offset + m;
    float inv_freq = metal::exp(-float(2u * d) * (9.210340371976184f / 128.0f));
    float ang = float(pos) * inv_freq;
    float cs  = metal::cos(ang);
    float sn  = metal::sin(ang);

    float y0 = x0 * cs - x1 * sn;
    float y1 = x1 * cs + x0 * sn;

    if (!is_k) {
        size_t dst = (size_t(m) * 32u + h) * 128u;
        q_out[dst + d]       = f32_to_bf16(y0);
        q_out[dst + d + 64u] = f32_to_bf16(y1);
    } else {
        size_t dst = (size_t(m) * 8u + h) * 128u;
        k_out[dst + d]       = f32_to_bf16(y0);
        k_out[dst + d + 64u] = f32_to_bf16(y1);
    }
}

// Grid: (32, 8, 1), TG: 128
kernel void dflash2_attn_bidir_reduce(
    device const float*         part_out [[buffer(0)]],
    device const float*         part_ml  [[buffer(1)]],
    device ushort*              out      [[buffer(2)]], // [8, 4096] BF16
    constant DFlash2AttnParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  d    [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, m = tgid.y;
    size_t base = (size_t(m) * 32u + h) * p.num_splits;
    float gmax = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) gmax = max(gmax, part_ml[(base + s) * 2u + 0u]);
    float gsum = 0.0f, acc = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float sm = part_ml[(base + s) * 2u + 0u], sl = part_ml[(base + s) * 2u + 1u];
        if (sl > 0.0f) {
            float fac = metal::exp(sm - gmax);
            gsum += sl * fac;
            acc  += part_out[(base + s) * 128u + d] * fac;
        }
    }
    out[size_t(m) * 4096u + h * 128u + d] = f32_to_bf16(acc / gsum);
}

// Experiment D5: Hardware simdgroup_half8x8 Shared-KV Bidirectional SWA-2048 FlashAttention!
// 1 TG (128 threads = 4 warps) computes ALL 4 GQA Q-heads x 8 block tokens = 32 queries per KV head!
// Cuts DFlash2 KV DRAM reads by 32x (1.28 GB -> 40 MB at kv=2048!), with 100% exact SWA-2048 visibility!
// Grid: (num_splits, 8 [kvh], 1), TG: 128 (4 warps x 32 lanes)
kernel void dflash2_attn_bidir_mma8(
    device const bf8*           Q_blk    [[buffer(0)]], // [8, 32, 16] bf8
    device const bf8*           K_cache  [[buffer(1)]], // [8, 2048, 16] bf8
    device const bf8*           V_cache  [[buffer(2)]], // [8, 2048, 16] bf8
    device const bf8*           K_blk    [[buffer(3)]], // [8, 8, 16] bf8
    device const bf8*           qkv_blk  [[buffer(4)]], // [8, 768] bf8 (V_blk at offset 640 bf8!)
    device ushort*              out      [[buffer(5)]], // [8, 4096] BF16
    device float*               part_out [[buffer(6)]], // [8, 32, num_splits, 128] FP32
    device float*               part_ml  [[buffer(7)]], // [8, 32, num_splits, 2] FP32
    constant DFlash2AttnParams& p        [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],        // x = split, y = kvh (0..7)
    uint  tid  [[thread_index_in_threadgroup]],         // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],      // 0..3 (Q-head within GQA-4 group!)
    uint  lane [[thread_index_in_simdgroup]]            // 0..31
) {
    constexpr uint  BK    = 16u;
    constexpr uint  D     = 128u;
    constexpr uint  LD    = 136u; // 128 + 8 pad -> Ks + Vs = 8.5 KB (3 TGs/core = 12 warps/core!)
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    uint split = tgid.x;
    uint kvh   = tgid.y;
    uint h     = kvh * 4u + sg;

    // Apple8 simdgroup_half8x8 lane -> (row = fm in 0..7, col pair = fn in {0,2,4,6})
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;

    uint k_origin  = (p.kv_len >= p.window) ? (p.kv_len - (p.window - 1u)) : 0u;
    uint ctx_total = p.kv_len - k_origin; // <= 2047
    uint total_k   = ctx_total + 8u;      // <= 2055
    uint chunk     = (((total_k + p.num_splits - 1u) / p.num_splits) + 15u) & ~15u;
    uint s_begin   = split * chunk;
    uint s_end     = min(total_k, s_begin + chunk);

    if (s_begin >= s_end) {
        if (p.num_splits > 1u && fn == 0) {
            size_t base = (size_t(fm) * 32u + h) * p.num_splits + split;
            part_ml[base * 2u + 0u] = -INFINITY;
            part_ml[base * 2u + 1u] = 0.0f;
        }
        return;
    }

    uint q_pos       = p.kv_len + uint(fm);
    uint k_beg_m     = (q_pos >= p.window) ? (q_pos - (p.window - 1u)) : 0u;
    uint min_idx     = k_beg_m - k_origin; // 0..7
    uint k_beg_7     = (p.kv_len + 7u >= p.window) ? (p.kv_len + 7u - (p.window - 1u)) : 0u;
    uint max_min_idx = k_beg_7 - k_origin;

    device const ushort* Q_u16 = (device const ushort*)Q_blk;
    simdgroup_half8x8 q_frag[16];
    #pragma unroll
    for (int db = 0; db < 16; ++db) {
        device const ushort* qp = Q_u16 + (size_t(fm) * 32u + h) * D + db * 8 + fn;
        half2 qv = half2(as_type<bfloat2>(*(device const ushort2*)qp));
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }

    simdgroup_float8x8 acc[16];
    #pragma unroll
    for (int db = 0; db < 16; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup half Ks[BK * LD];
    threadgroup half Vs[BK * LD];

    device const bf8* kh = K_cache + size_t(kvh) * p.kv_cap * 16u;
    device const bf8* vh = V_cache + size_t(kvh) * p.kv_cap * 16u;
    uint mask_ring = p.kv_cap - 1u;

    uint r0  = tid >> 4;   // 0..7
    uint c16 = tid & 15u;  // 0..15 (16 lanes x 8 elems = 128!)
    uint col = c16 * 8u;

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    const float qscale = p.scale * LOG2E;

    for (uint k0 = s_begin; k0 < s_end; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK <= ctx_total) {
            // Fast unbranched interior context tile (99% of tiles!)
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) {
                uint r    = r0 + rr * 8u;
                uint slot = (k_origin + k0 + r) & mask_ring;
                bf8 kv = kh[size_t(slot) * 16u + c16];
                bf8 vv = vh[size_t(slot) * 16u + c16];
                *(threadgroup half4*)(&Ks[r * LD + col + 0u]) = half4(kv.lo);
                *(threadgroup half4*)(&Ks[r * LD + col + 4u]) = half4(kv.hi);
                *(threadgroup half4*)(&Vs[r * LD + col + 0u]) = half4(vv.lo);
                *(threadgroup half4*)(&Vs[r * LD + col + 4u]) = half4(vv.hi);
            }
        } else {
            // Tail tile: mixes context keys + 8 block keys + zero-pad past s_end
            #pragma unroll
            for (uint rr = 0u; rr < 2u; ++rr) {
                uint r    = r0 + rr * 8u;
                uint kidx = k0 + r;
                half4 klo = half4(0.0h), khi = half4(0.0h);
                half4 vlo = half4(0.0h), vhi = half4(0.0h);
                if (kidx < s_end) {
                    bf8 kv, vv;
                    if (kidx < ctx_total) {
                        uint slot = (k_origin + kidx) & mask_ring;
                        kv = kh[size_t(slot) * 16u + c16];
                        vv = vh[size_t(slot) * 16u + c16];
                    } else {
                        uint bm = kidx - ctx_total;
                        kv = K_blk[(size_t(bm) * 8u + kvh) * 16u + c16];
                        vv = qkv_blk[size_t(bm) * 768u + 640u + kvh * 16u + c16];
                    }
                    klo = half4(kv.lo); khi = half4(kv.hi);
                    vlo = half4(vv.lo); vhi = half4(vv.hi);
                }
                *(threadgroup half4*)(&Ks[r * LD + col + 0u]) = klo;
                *(threadgroup half4*)(&Ks[r * LD + col + 4u]) = khi;
                *(threadgroup half4*)(&Vs[r * LD + col + 0u]) = vlo;
                *(threadgroup half4*)(&Vs[r * LD + col + 4u]) = vhi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 scores[2];
        scores[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        scores[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int db = 0; db < 16; ++db) {
            simdgroup_half8x8 k0f, k1f;
            simdgroup_load(k0f, Ks + 0u * LD + db * 8, LD, ulong2(0), true);
            simdgroup_load(k1f, Ks + 8u * LD + db * 8, LD, ulong2(0), true);
            simdgroup_multiply_accumulate(scores[0], q_frag[db], k0f, scores[0]);
            simdgroup_multiply_accumulate(scores[1], q_frag[db], k1f, scores[1]);
        }

        float tile_max = -INFINITY;
        bool all_valid = (k0 >= max_min_idx) && (k0 + BK <= s_end);
        if (all_valid) {
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    float s = scores[kb].thread_elements()[e] * qscale;
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        } else {
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    uint kidx = k0 + uint(kb) * 8u + uint(fn) + uint(e);
                    bool vis = (kidx >= min_idx) && (kidx < s_end);
                    float s = vis ? (scores[kb].thread_elements()[e] * qscale) : -INFINITY;
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));

        float new_max  = max(row_max, tile_max);
        bool  has_val  = (new_max > -INFINITY);
        float factor   = (row_max > -INFINITY && has_val) ? fast::exp2(row_max - new_max) : 0.0f;
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[2];
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            for (int e = 0; e < 2; ++e) {
                float s  = scores[kb].thread_elements()[e];
                float pr = (has_val && s > -INFINITY) ? fast::exp2(s - new_max) : 0.0f;
                probs[kb].thread_elements()[e] = half(pr);
                tile_sum += pr;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        for (int db = 0; db < 16; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            simdgroup_half8x8 v0f, v1f;
            simdgroup_load(v0f, Vs + 0u * LD + db * 8, LD);
            simdgroup_load(v1f, Vs + 8u * LD + db * 8, LD);
            simdgroup_multiply_accumulate(acc[db], probs[0], v0f, acc[db]);
            simdgroup_multiply_accumulate(acc[db], probs[1], v1f, acc[db]);
        }
    }

    if (p.num_splits == 1u) {
        float inv_sum = 1.0f / row_sum;
        device ushort* op = out + size_t(fm) * 4096u + h * D;
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            uint c0 = uint(db) * 8u + uint(fn);
            op[c0 + 0u] = f32_to_bf16(acc[db].thread_elements()[0] * inv_sum);
            op[c0 + 1u] = f32_to_bf16(acc[db].thread_elements()[1] * inv_sum);
        }
    } else {
        size_t base = (size_t(fm) * 32u + h) * p.num_splits + split;
        if (row_sum > 0.0f) {
            device float* po = part_out + base * D;
            #pragma unroll
            for (int db = 0; db < 16; ++db) {
                uint c0 = uint(db) * 8u + uint(fn);
                po[c0 + 0u] = acc[db].thread_elements()[0];
                po[c0 + 1u] = acc[db].thread_elements()[1];
            }
        }
        if (fn == 0) {
            part_ml[base * 2u + 0u] = (row_sum > 0.0f) ? (row_max * LN2) : -INFINITY;
            part_ml[base * 2u + 1u] = row_sum;
        }
    }
}

// Hardware FP16-MMA Fused Gate + Up + Standard SiLU SwiGLU for intermediate_size = 6912!
// Grid: (6912 / 16 = 432, 1, 1), TG: 128
kernel void dflash2_mlp_gate_up_swiglu_block8(
    device const bf8* X      [[buffer(0)]], // [8, 288] bf8
    device const bf8* W_gate [[buffer(1)]], // [6912, 288] bf8
    device const bf8* W_up   [[buffer(2)]], // [6912, 288] bf8
    device ushort*    Y_out  [[buffer(3)]], // [8, 6912] BF16
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint LDX = 12u;
    constexpr uint LDW = 68u;
    uint pair_grp = sg >> 1;      // 0 or 1
    uint is_up    = sg & 1u;      // 0=gate, 1=up
    uint row_base = tgid * 16u + pair_grp * 8u;

    threadgroup half Xs[64 * LDX];
    threadgroup half Ws[4][8 * LDW];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r4 = lane >> 3;
    uint q8 = lane & 7u;
    device const bf8* Wp  = is_up ? W_up : W_gate;
    device const bf8* wp0 = Wp + size_t(row_base + r4) * 288u;
    device const bf8* wp1 = Wp + size_t(row_base + r4 + 4u) * 288u;

    uint xm_tok = tid >> 3;
    uint xq     = tid & 7u;
    uint xk8    = xq * 8u;
    device const bf8* xp = X + size_t(xm_tok) * 288u;

    bf8 wb0_cur = wp0[q8];
    bf8 wb1_cur = wp1[q8];
    bf8 xb_cur;
    if (tid < 64u) xb_cur = xp[xq];

    for (uint k0 = 0u; k0 < 288u; k0 += 8u) {
        if (tid < 64u) {
            half4 xlo = half4(xb_cur.lo), xhi = half4(xb_cur.hi);
            Xs[(xk8 + 0u) * LDX + xm_tok] = xlo.x;
            Xs[(xk8 + 1u) * LDX + xm_tok] = xlo.y;
            Xs[(xk8 + 2u) * LDX + xm_tok] = xlo.z;
            Xs[(xk8 + 3u) * LDX + xm_tok] = xlo.w;
            Xs[(xk8 + 4u) * LDX + xm_tok] = xhi.x;
            Xs[(xk8 + 5u) * LDX + xm_tok] = xhi.y;
            Xs[(xk8 + 6u) * LDX + xm_tok] = xhi.z;
            Xs[(xk8 + 7u) * LDX + xm_tok] = xhi.w;
        }
        *(threadgroup half4*)(&Ws[sg][(r4 + 0u) * LDW + q8 * 8u + 0u]) = half4(wb0_cur.lo);
        *(threadgroup half4*)(&Ws[sg][(r4 + 0u) * LDW + q8 * 8u + 4u]) = half4(wb0_cur.hi);
        *(threadgroup half4*)(&Ws[sg][(r4 + 4u) * LDW + q8 * 8u + 0u]) = half4(wb1_cur.lo);
        *(threadgroup half4*)(&Ws[sg][(r4 + 4u) * LDW + q8 * 8u + 4u]) = half4(wb1_cur.hi);

        if (k0 + 8u < 288u) {
            wb0_cur = wp0[k0 + 8u + q8];
            wb1_cur = wp1[k0 + 8u + q8];
            if (tid < 64u) xb_cur = xp[k0 + 8u + xq];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, &Ws[sg][kk * 8u], LDW);
            simdgroup_load(mX, &Xs[(kk * 8u) * LDX], LDX);
            simdgroup_multiply_accumulate(acc, mW, mX, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs_sg = (threadgroup float*)&Ws[sg][0];
    simdgroup_store(acc, Cs_sg, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = tid >> 3; // 0..15
    uint m     = tid & 7u; // 0..7
    uint pg    = out_r >> 3;
    uint lr    = out_r & 7u;
    threadgroup float* Cg = (threadgroup float*)&Ws[pg * 2u + 0u][0];
    threadgroup float* Cu = (threadgroup float*)&Ws[pg * 2u + 1u][0];
    float g = bf16_to_f32(f32_to_bf16(Cg[lr * 8u + m]));
    float u = bf16_to_f32(f32_to_bf16(Cu[lr * 8u + m]));
    Y_out[size_t(m) * 6912u + (tgid * 16u + out_r)] = f32_to_bf16((g * fast_sigmoid(g)) * u);
}

// ----------------------------------------------------------------------------
// 4. Exact BF16 Draft Unary LM Head (RAW un-softcapped!) + Exact Global Top-16
//    + Single-TG Rank-256 Candidate Path Selector (post-correction softcap=30!)
// ----------------------------------------------------------------------------

// Grid: (1001, 1, 1), TG: 160 (5 warps x 5 8-row blocks = 200 rows/slice = ZERO imbalance!)
// Outputs sorted Top-16 per slice per position -> cand_v[pos, sl*16 + k], cand_i[pos, sl*16 + k].
kernel void dflash2_lm_head_bf16_top16(
    device const half*         X_f16_T [[buffer(0)]], // [2304, 8] FP16 (rows 1..count of final norm!)
    device const bf8*          W_unemb [[buffer(1)]], // [V, 288] bf8
    device float*              cand_v  [[buffer(2)]], // [count, num_slices * 16] FP32
    device int*                cand_i  [[buffer(3)]], // [count, num_slices * 16] int32
    constant DFlash2LmParams&  p       [[buffer(4)]],
    uint sl   [[threadgroup_position_in_grid]],       // 0..1000
    uint tid  [[thread_index_in_threadgroup]],        // 0..159
    uint lane [[thread_index_in_simdgroup]],          // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]      // 0..4
) {
    uint v_start = sl * p.slice_len;
    uint v_end   = min(v_start + p.slice_len, p.V);
    uint n_rows  = (v_start < p.V) ? (v_end - v_start) : 0u;
    uint n_blks  = (n_rows + 7u) >> 3; // <= 25

    constexpr uint LDW = 68u;
    threadgroup half  tg_W[5][8 * LDW];   // 5.44 KB
    threadgroup float tg_lg[7][200];      // 5.60 KB -> total 11.04 KB (2 TGs/core = 10 warps/core!)

    const uint r4 = lane >> 3;            // 0..3
    const uint q8 = lane & 7u;            // 0..7 (128B cache-line per row!)
    const uint r_out_lane = lane >> 2;    // 0..7
    const uint c_pair     = lane & 3u;    // 0..3
    threadgroup float* tg_C_sg = (threadgroup float*)&tg_W[sg][0];

    for (uint blk = sg; blk < n_blks; blk += 5u) {
        uint vr0 = min(v_start + blk * 8u + r4,      p.V - 1u);
        uint vr1 = min(v_start + blk * 8u + r4 + 4u, p.V - 1u);
        device const bf8* wp0 = W_unemb + size_t(vr0) * 288u;
        device const bf8* wp1 = W_unemb + size_t(vr1) * 288u;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        bf8 wb0_cur = wp0[q8];
        bf8 wb1_cur = wp1[q8];

        for (uint k0 = 0u; k0 < 288u; k0 += 8u) {
            *(threadgroup half4*)(&tg_W[sg][(r4 + 0u) * LDW + q8 * 8u + 0u]) = half4(wb0_cur.lo);
            *(threadgroup half4*)(&tg_W[sg][(r4 + 0u) * LDW + q8 * 8u + 4u]) = half4(wb0_cur.hi);
            *(threadgroup half4*)(&tg_W[sg][(r4 + 4u) * LDW + q8 * 8u + 0u]) = half4(wb1_cur.lo);
            *(threadgroup half4*)(&tg_W[sg][(r4 + 4u) * LDW + q8 * 8u + 4u]) = half4(wb1_cur.hi);

            if (k0 + 8u < 288u) {
                wb0_cur = wp0[k0 + 8u + q8];
                wb1_cur = wp1[k0 + 8u + q8];
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            device const half* xbase = X_f16_T + size_t(k0) * 8u * 8u; // k0*8 half-rows * 8 cols
            #pragma unroll
            for (uint kk = 0u; kk < 8u; ++kk) {
                simdgroup_half8x8 mW, mX;
                simdgroup_load(mW, &tg_W[sg][kk * 8u], LDW);
                simdgroup_load(mX, xbase + kk * 64u, 8);
                simdgroup_multiply_accumulate(acc, mW, mX, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, tg_C_sg, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint r_out = blk * 8u + r_out_lane;
        if (r_out < n_rows) {
            uint c0 = c_pair * 2u;
            uint c1 = c0 + 1u;
            if (c0 < p.count) tg_lg[c0][r_out] = tg_C_sg[r_out_lane * 8u + c0];
            if (c1 < p.count) tg_lg[c1][r_out] = tg_C_sg[r_out_lane * 8u + c1];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Extract exact descending Top-16 per position within this 200-row slice!
    for (uint pos = sg; pos < p.count; pos += 5u) {
        size_t base_out = (size_t(pos) * p.num_slices + sl) * 16u;
        for (uint k = 0u; k < 16u; ++k) {
            float bv = -INFINITY;
            int   bi = -1;
            for (uint r = lane; r < n_rows; r += 32u) {
                float val = tg_lg[pos][r];
                if (val > bv) { bv = val; bi = int(r); }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int   oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                if (bi >= 0) {
                    cand_v[base_out + k] = bv;
                    cand_i[base_out + k] = int(v_start + uint(bi));
                    tg_lg[pos][bi] = -INFINITY;
                } else {
                    cand_v[base_out + k] = -1e30f;
                    cand_i[base_out + k] = 0;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 100% Exact Global Top-16 Reduction across num_slices (<= 1024) sorted slice lists!
// Each thread owns up to 4 slices with a cursor (reads ONLY 1001 + 16 items per pos = < 5 us!)
// Grid: (count, 1, 1), TG: 256 (8 simdgroups)
kernel void dflash2_top16_reduce(
    device const float*       cand_v  [[buffer(0)]], // [count, num_slices * 16] FP32
    device const int*         cand_i  [[buffer(1)]], // [count, num_slices * 16] int32
    device float*             top16_v [[buffer(2)]], // [7, 16] FP32
    device int*               top16_i [[buffer(3)]], // [7, 16] int32
    constant DFlash2LmParams& p       [[buffer(4)]],
    uint pos  [[threadgroup_position_in_grid]],      // 0..count-1
    uint tid  [[thread_index_in_threadgroup]],       // 0..255
    uint lane [[thread_index_in_simdgroup]],         // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]     // 0..7
) {
    size_t pos_base = size_t(pos) * p.num_slices * 16u;
    uint  ptr[4];
    float cur_v[4];
    int   cur_i[4];

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint sl = tid + j * 256u;
        ptr[j] = 0u;
        if (sl < p.num_slices) {
            cur_v[j] = cand_v[pos_base + size_t(sl) * 16u];
            cur_i[j] = cand_i[pos_base + size_t(sl) * 16u];
        } else {
            cur_v[j] = -INFINITY;
            cur_i[j] = 0x7fffffff;
        }
    }

    threadgroup float sv[8];
    threadgroup int   si[8];
    threadgroup uint  sw[8];
    threadgroup uint  tg_win_sl;

    for (uint k = 0u; k < 16u; ++k) {
        float lv = cur_v[0];
        int   li = cur_i[0];
        uint  lw = tid;
        #pragma unroll
        for (uint j = 1u; j < 4u; ++j) {
            float v = cur_v[j];
            int   id = cur_i[j];
            if (v > lv || (v == lv && id < li)) {
                lv = v; li = id; lw = tid + j * 256u;
            }
        }

        // Warp reduce
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(lv, off);
            int   oi = simd_shuffle_xor(li, off);
            uint  ow = simd_shuffle_xor(lw, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; lw = ow; }
        }
        if (lane == 0u) { sv[sg] = lv; si[sg] = li; sw[sg] = lw; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = sv[0]; int bi = si[0]; uint bw = sw[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) {
                    bv = sv[s]; bi = si[s]; bw = sw[s];
                }
            }
            top16_v[pos * 16u + k] = bv;
            top16_i[pos * 16u + k] = bi;
            tg_win_sl = bw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint win_sl = tg_win_sl;
        if ((win_sl & 255u) == tid) {
            uint j = win_sl >> 8;
            ptr[j] += 1u;
            if (ptr[j] < 16u) {
                cur_v[j] = cand_v[pos_base + size_t(win_sl) * 16u + ptr[j]];
                cur_i[j] = cand_i[pos_base + size_t(win_sl) * 16u + ptr[j]];
            } else {
                cur_v[j] = -INFINITY;
                cur_i[j] = 0x7fffffff;
            }
        }
    }
}

// Experiment D4a: Ultra-Fast 5-TG/core (25 warps/core!) Zero-tg_lg Affine-Q4 Top-4/slice LM Head!
// Uses repacked uchar4 nibble layout (3x fewer ALU ops) + warp-local register Top-4 (5.92 KB TG mem!)
// Grid: (1001, 1, 1), TG: 160 (5 warps x 5 8-row blocks = 200 rows/slice = ZERO imbalance!)
kernel void dflash2_lm_head_q4_top4(
    device const half*         X_f16_T [[buffer(0)]], // [2304, 8] FP16
    device const uint4*        W_q4    [[buffer(1)]], // [V_blks, 72, 8] uint4 (repacked low/high nibbles!)
    device const half2*        W_sb    [[buffer(2)]], // [V_blks, 72, 8] half2(scale, bias)
    device float*              cand_v  [[buffer(3)]], // [count, num_slices * 4] FP32
    device int*                cand_i  [[buffer(4)]], // [count, num_slices * 4] int32
    constant DFlash2LmParams&  p       [[buffer(5)]],
    uint sl   [[threadgroup_position_in_grid]],       // 0..1000
    uint tid  [[thread_index_in_threadgroup]],        // 0..159
    uint lane [[thread_index_in_simdgroup]],          // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]      // 0..4
) {
    uint v_start   = sl * p.slice_len;
    uint v_end     = min(v_start + p.slice_len, p.V);
    uint n_rows    = (v_start < p.V) ? (v_end - v_start) : 0u;
    uint n_blks    = (n_rows + 7u) >> 3; // <= 25 (EXACT 5 * 5!)
    uint blk_start = v_start >> 3;

    constexpr uint LDW = 68u;
    threadgroup half  tg_W[5][8 * LDW];   // 5.44 KB (reused for tg_C_sg!)
    threadgroup half  tg_v[5][4][8];      // 0.32 KB
    threadgroup uchar tg_r[5][4][8];      // 0.16 KB -> total 5.92 KB (5 TGs/core = 25 warps/core!)

    const uint sub_g    = lane >> 4;        // 0..1
    const uint row_in_8 = (lane >> 1) & 7u; // 0..7
    const uint sub_w    = lane & 1u;        // 0..1
    const uint wdst_off = row_in_8 * LDW + sub_g * 32u + sub_w * 16u;
    threadgroup float* tg_C_sg = (threadgroup float*)&tg_W[sg][0];

    half  wv0 = half(-65000.0h), wv1 = half(-65000.0h), wv2 = half(-65000.0h), wv3 = half(-65000.0h);
    uchar wr0 = 255u, wr1 = 255u, wr2 = 255u, wr3 = 255u;

    for (uint blk = sg; blk < n_blks; blk += 5u) {
        uint g_blk = blk_start + blk;
        device const uint2* wp = (device const uint2*)(W_q4 + size_t(g_blk) * 72u * 8u);
        device const half2* sp = W_sb + size_t(g_blk) * 72u * 8u;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint2 w2_cur = wp[lane];
        half2 sb_cur = sp[sub_g * 8u + row_in_8];

        for (uint g2 = 0u; g2 < 36u; ++g2) {
            half sc = sb_cur.x, bi = sb_cur.y;
            uchar4 b0 = as_type<uchar4>(w2_cur.x);
            uchar4 b1 = as_type<uchar4>(w2_cur.y);
            threadgroup half* wd = &tg_W[sg][wdst_off];
            *(threadgroup half4*)(wd +  0u) = half4(b0 & uchar4(0x0Fu)) * sc + bi;
            *(threadgroup half4*)(wd +  4u) = half4(b0 >> 4u)           * sc + bi;
            *(threadgroup half4*)(wd +  8u) = half4(b1 & uchar4(0x0Fu)) * sc + bi;
            *(threadgroup half4*)(wd + 12u) = half4(b1 >> 4u)           * sc + bi;

            if (g2 + 1u < 36u) {
                w2_cur = wp[(g2 + 1u) * 32u + lane];
                sb_cur = sp[((g2 + 1u) * 2u + sub_g) * 8u + row_in_8];
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            device const half* xbase = X_f16_T + size_t(g2) * 64u * 8u;
            #pragma unroll
            for (uint kk = 0u; kk < 8u; ++kk) {
                simdgroup_half8x8 mW, mX;
                simdgroup_load(mW, &tg_W[sg][kk * 8u], LDW);
                simdgroup_load(mX, xbase + kk * 64u, 8);
                simdgroup_multiply_accumulate(acc, mW, mX, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, tg_C_sg, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < p.count) {
            uint row_base = blk * 8u;
            uint row_lim  = min(8u, n_rows - row_base);
            for (uint r = 0u; r < row_lim; ++r) {
                half  val = half(tg_C_sg[r * 8u + lane]);
                uchar rid = uchar(row_base + r);
                if (val > wv3) {
                    if (val > wv0) {
                        wv3 = wv2; wr3 = wr2; wv2 = wv1; wr2 = wr1; wv1 = wv0; wr1 = wr0; wv0 = val; wr0 = rid;
                    } else if (val > wv1) {
                        wv3 = wv2; wr3 = wr2; wv2 = wv1; wr2 = wr1; wv1 = val; wr1 = rid;
                    } else if (val > wv2) {
                        wv3 = wv2; wr3 = wr2; wv2 = val; wr2 = rid;
                    } else {
                        wv3 = val; wr3 = rid;
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < p.count) {
        tg_v[sg][0][lane] = wv0; tg_r[sg][0][lane] = wr0;
        tg_v[sg][1][lane] = wv1; tg_r[sg][1][lane] = wr1;
        tg_v[sg][2][lane] = wv2; tg_r[sg][2][lane] = wr2;
        tg_v[sg][3][lane] = wv3; tg_r[sg][3][lane] = wr3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.count) {
        uint pos = tid;
        half  b0 = half(-65000.0h), b1 = half(-65000.0h), b2 = half(-65000.0h), b3 = half(-65000.0h);
        uchar r0 = 255u, r1 = 255u, r2 = 255u, r3 = 255u;
        for (uint s = 0u; s < 5u; ++s) {
            for (uint k = 0u; k < 4u; ++k) {
                uchar rid = tg_r[s][k][pos];
                if (rid == 255u) continue;
                half val = tg_v[s][k][pos];
                if (val > b3 || (val == b3 && rid < r3)) {
                    if (val > b0 || (val == b0 && rid < r0)) {
                        b3 = b2; r3 = r2; b2 = b1; r2 = r1; b1 = b0; r1 = r0; b0 = val; r0 = rid;
                    } else if (val > b1 || (val == b1 && rid < r1)) {
                        b3 = b2; r3 = r2; b2 = b1; r2 = r1; b1 = val; r1 = rid;
                    } else if (val > b2 || (val == b2 && rid < r2)) {
                        b3 = b2; r3 = r2; b2 = val; r2 = rid;
                    } else {
                        b3 = val; r3 = rid;
                    }
                }
            }
        }
        size_t base_out = (size_t(pos) * p.num_slices + sl) * 4u;
        cand_v[base_out + 0u] = (r0 != 255u) ? float(b0) : -1e30f;
        cand_i[base_out + 0u] = (r0 != 255u) ? int(v_start + uint(r0)) : 0;
        cand_v[base_out + 1u] = (r1 != 255u) ? float(b1) : -1e30f;
        cand_i[base_out + 1u] = (r1 != 255u) ? int(v_start + uint(r1)) : 0;
        cand_v[base_out + 2u] = (r2 != 255u) ? float(b2) : -1e30f;
        cand_i[base_out + 2u] = (r2 != 255u) ? int(v_start + uint(r2)) : 0;
        cand_v[base_out + 3u] = (r3 != 255u) ? float(b3) : -1e30f;
        cand_i[base_out + 3u] = (r3 != 255u) ? int(v_start + uint(r3)) : 0;
    }
}

// FUSED: Exact Global Top-32 Merge (2-Barrier Warp-Tree!) + Exact BF16 Unary Re-Score + Warp Top-16!
// Cuts 66 TG barriers -> 3 TG barriers with 100% bit-identical Top-32 -> Top-16 output!
// Grid: (count, 1, 1), TG: 256 (8 simdgroups x 4 candidates/sg = 32 exact BF16 dot products!)
kernel void dflash2_top32_rescore_bf16_top16(
    device const float*       cand_v   [[buffer(0)]], // [count, num_slices * 4] FP32
    device const int*         cand_i   [[buffer(1)]], // [count, num_slices * 4] int32
    device const bf8*         X_norm   [[buffer(2)]], // [8, 288] bf8 (read row pos+1!)
    device const bf8*         W_unemb  [[buffer(3)]], // [V, 288] bf8
    device float*             top16_v  [[buffer(4)]], // [7, 16] FP32 (EXACT BF16 unary!)
    device int*               top16_i  [[buffer(5)]], // [7, 16] int32
    constant DFlash2LmParams& p        [[buffer(6)]],
    uint pos  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],        // 0..255
    uint lane [[thread_index_in_simdgroup]],          // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]      // 0..7
) {
    size_t pos_base = size_t(pos) * p.num_slices * 4u;
    uint  ptr[4];
    float cur_v[4];
    int   cur_i[4];

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint sl = tid + j * 256u;
        ptr[j] = 0u;
        if (sl < p.num_slices) {
            cur_v[j] = cand_v[pos_base + size_t(sl) * 4u];
            cur_i[j] = cand_i[pos_base + size_t(sl) * 4u];
        } else {
            cur_v[j] = -INFINITY;
            cur_i[j] = 0x7fffffff;
        }
    }

    threadgroup float tg_wv[8][32]; // 1.0 KB
    threadgroup int   tg_wi[8][32]; // 1.0 KB
    threadgroup int   tg_cand32[32];
    threadgroup float tg_exact32[32];
    threadgroup float tg_x[2304];   // 9.0 KB

    // Stage A1: Per-warp exact Top-32 extraction (ALL 8 warps in parallel, ZERO TG barriers!)
    for (uint k = 0u; k < 32u; ++k) {
        float lv = cur_v[0];
        int   li = cur_i[0];
        uint  lw = lane;
        #pragma unroll
        for (uint j = 1u; j < 4u; ++j) {
            float v  = cur_v[j];
            int   id = cur_i[j];
            if (v > lv || (v == lv && id < li)) {
                lv = v; li = id; lw = lane + j * 32u;
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(lv, off);
            int   oi = simd_shuffle_xor(li, off);
            uint  ow = simd_shuffle_xor(lw, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; lw = ow; }
        }
        if (lane == 0u) { tg_wv[sg][k] = lv; tg_wi[sg][k] = li; }
        if ((lw & 31u) == lane) {
            uint j  = lw >> 5;
            uint sl = tid + j * 256u;
            ptr[j] += 1u;
            if (ptr[j] < 4u && sl < p.num_slices) {
                cur_v[j] = cand_v[pos_base + size_t(sl) * 4u + ptr[j]];
                cur_i[j] = cand_i[pos_base + size_t(sl) * 4u + ptr[j]];
            } else {
                cur_v[j] = -INFINITY;
                cur_i[j] = 0x7fffffff;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

    // Stage A2 + Load X_norm[pos+1] overlapped: Warp 0 merges 8 sorted lists in registers (ZERO barriers!)
    device const bf8* xp = X_norm + size_t(pos + 1u) * 288u;
    for (uint i = tid; i < 288u; i += 256u) {
        bf8 xb = xp[i];
        *(threadgroup float4*)(tg_x + i * 8u + 0u) = float4(xb.lo);
        *(threadgroup float4*)(tg_x + i * 8u + 4u) = float4(xb.hi);
    }
    if (sg == 0u) {
        uint  wptr = 0u;
        float wv   = (lane < 8u) ? tg_wv[lane][0] : -INFINITY;
        int   wi   = (lane < 8u) ? tg_wi[lane][0] : 0x7fffffff;
        for (uint k = 0u; k < 32u; ++k) {
            float bv = wv; int bi = wi; uint bw = lane;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int   oi = simd_shuffle_xor(bi, off);
                uint  ow = simd_shuffle_xor(bw, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bw = ow; }
            }
            if (lane == 0u) tg_cand32[k] = bi;
            if (lane == bw) {
                wptr += 1u;
                wv = (wptr < 32u) ? tg_wv[lane][wptr] : -INFINITY;
                wi = (wptr < 32u) ? tg_wi[lane][wptr] : 0x7fffffff;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

    // Stage B: Exact BF16 dot-product for all 32 candidates (8 warps x 4 rows)
    for (uint r = 0u; r < 4u; ++r) {
        uint k = sg * 4u + r;
        int cid = tg_cand32[k];
        device const bf8* wp = W_unemb + size_t(cid) * 288u;
        float acc = 0.0f;
        for (uint i = lane; i < 288u; i += 32u) {
            bf8 wb = wp[i];
            float4 xlo = *(threadgroup const float4*)(tg_x + i * 8u + 0u);
            float4 xhi = *(threadgroup const float4*)(tg_x + i * 8u + 4u);
            acc += dot(xlo, float4(wb.lo)) + dot(xhi, float4(wb.hi));
        }
        acc = simd_sum(acc);
        if (lane == 0u) tg_exact32[k] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3

    // Stage C: Warp-parallel exact descending Top-16 out of 32 exact BF16 logits!
    if (sg == 0u) {
        float ev = tg_exact32[lane];
        int   ei = tg_cand32[lane];
        for (uint out_k = 0u; out_k < 16u; ++out_k) {
            float bv = ev; int bi = ei; uint bl = lane;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int   oi = simd_shuffle_xor(bi, off);
                uint  ol = simd_shuffle_xor(bl, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            }
            if (lane == 0u) {
                top16_v[pos * 16u + out_k] = bv;
                top16_i[pos * 16u + out_k] = bi;
            }
            if (lane == bl) { ev = -INFINITY; ei = 0x7fffffff; }
        }
    }
}

// Single-TG Sequential Candidate Path Selector for all `count` (1..7) positions!
// scores[k] = softcap * tanh((unary[pos, k] + dot(pred_cb[prev] * h_proj[pos+1], succ_cb[cand_i[pos, k]])) / softcap)
// Grid: (1, 1, 1), TG: 256 (8 simdgroups x 32 lanes; each warp scores 2 of the 16 candidates in 1 coalesced 512B burst!)
kernel void dflash2_candidate_select(
    device const float*          top16_v    [[buffer(0)]], // [7, 16] FP32 (raw un-softcapped!)
    device const int*            top16_i    [[buffer(1)]], // [7, 16] int32
    device const ushort*         h_proj     [[buffer(2)]], // [8, 256] BF16 (read rows 1..count!)
    device const ushort*         pred_cb    [[buffer(3)]], // [V_pad, 256] BF16
    device const bf8*            succ_cb    [[buffer(4)]], // [V_pad, 32] bf8 (256 bf16)
    device int*                  draft_toks [[buffer(5)]], // [8] int32 (slot 0=anchor, writes 1..count)
    device float*                draft_conf [[buffer(6)]], // [8] FP32 (writes 0..count-1)
    constant DFlash2SelectParams& p         [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],             // 0..255
    uint lane [[thread_index_in_simdgroup]],               // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]           // 0..7
) {
    threadgroup int   tg_prev;
    threadgroup float tg_q[256];
    threadgroup float tg_scores[16];

    if (tid == 0u) tg_prev = draft_toks[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < p.count; ++pos) {
        int prev = tg_prev;
        float pr = bf16_to_f32(pred_cb[size_t(prev) * 256u + tid]);
        float hr = bf16_to_f32(h_proj[size_t(pos + 1u) * 256u + tid]);
        tg_q[tid] = pr * hr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 qlo = *(threadgroup const float4*)(tg_q + lane * 8u + 0u);
        float4 qhi = *(threadgroup const float4*)(tg_q + lane * 8u + 4u);

        uint k0 = sg;
        int cid0 = top16_i[pos * 16u + k0];
        bf8 s0 = succ_cb[size_t(cid0) * 32u + lane];
        float d0 = simd_sum(dot(qlo, float4(s0.lo)) + dot(qhi, float4(s0.hi)));
        if (lane == 0u) {
            float raw = top16_v[pos * 16u + k0] + d0;
            tg_scores[k0] = (p.softcap > 0.0f) ? (p.softcap * metal::precise::tanh(raw / p.softcap)) : raw;
        }

        uint k1 = sg + 8u;
        int cid1 = top16_i[pos * 16u + k1];
        bf8 s1 = succ_cb[size_t(cid1) * 32u + lane];
        float d1 = simd_sum(dot(qlo, float4(s1.lo)) + dot(qhi, float4(s1.hi)));
        if (lane == 0u) {
            float raw = top16_v[pos * 16u + k1] + d1;
            tg_scores[k1] = (p.softcap > 0.0f) ? (p.softcap * metal::precise::tanh(raw / p.softcap)) : raw;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = tg_scores[0];
            int   bi = top16_i[pos * 16u + 0u];
            for (uint k = 1u; k < 16u; ++k) {
                float sc = tg_scores[k];
                int   id = top16_i[pos * 16u + k];
                if (sc > bv || (sc == bv && id < bi)) { bv = sc; bi = id; }
            }
            float z = 0.0f;
            for (uint k = 0u; k < 16u; ++k) z += metal::exp(tg_scores[k] - bv);
            tg_prev = bi;
            draft_toks[pos + 1u] = bi;
            draft_conf[pos]      = (z > 0.0f) ? (1.0f / z) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct DFlash2SampleSelectParams {
    uint  count;
    float softcap;
    float inv_temp;
    float top_p;
    uint  rng_lo;
    uint  rng_hi;
};

// Stochastic Autoregressive DFlash 2 Candidate Path Selector (Exact top_p + temp proposal q_j(d_j | d_<j)!)
// Emits sampled draft_toks[1..count] AND exact 16-entry proposal distribution (draft_q_ids, draft_q_probs)!
// Grid: (1, 1, 1), TG: 256
kernel void dflash2_candidate_select_sample(
    device const float*                top16_v       [[buffer(0)]], // [7, 16] FP32 (raw un-softcapped!)
    device const int*                  top16_i       [[buffer(1)]], // [7, 16] int32
    device const ushort*               h_proj        [[buffer(2)]], // [8, 256] BF16
    device const ushort*               pred_cb       [[buffer(3)]], // [V_pad, 256] BF16
    device const bf8*                  succ_cb       [[buffer(4)]], // [V_pad, 32] bf8
    device int*                        draft_toks    [[buffer(5)]], // [8] int32 (slot 0=anchor, writes 1..count)
    device float*                      draft_conf    [[buffer(6)]], // [8] FP32 (writes 0..count-1)
    device int*                        draft_q_ids   [[buffer(7)]], // [7, 16] int32
    device float*                      draft_q_probs [[buffer(8)]], // [7, 16] FP32
    constant DFlash2SampleSelectParams& p            [[buffer(9)]],
    uint tid  [[thread_index_in_threadgroup]],                      // 0..255
    uint lane [[thread_index_in_simdgroup]],                        // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]                    // 0..7
) {
    threadgroup int   tg_prev;
    threadgroup float tg_q[256];
    threadgroup float tg_scores[16];

    if (tid == 0u) tg_prev = draft_toks[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < p.count; ++pos) {
        int prev = tg_prev;
        float pr = bf16_to_f32(pred_cb[size_t(prev) * 256u + tid]);
        float hr = bf16_to_f32(h_proj[size_t(pos + 1u) * 256u + tid]);
        tg_q[tid] = pr * hr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 qlo = *(threadgroup const float4*)(tg_q + lane * 8u + 0u);
        float4 qhi = *(threadgroup const float4*)(tg_q + lane * 8u + 4u);

        uint k0 = sg;
        int cid0 = top16_i[pos * 16u + k0];
        bf8 s0 = succ_cb[size_t(cid0) * 32u + lane];
        float d0 = simd_sum(dot(qlo, float4(s0.lo)) + dot(qhi, float4(s0.hi)));
        if (lane == 0u) {
            float raw = top16_v[pos * 16u + k0] + d0;
            tg_scores[k0] = (p.softcap > 0.0f) ? (p.softcap * metal::precise::tanh(raw / p.softcap)) : raw;
        }

        uint k1 = sg + 8u;
        int cid1 = top16_i[pos * 16u + k1];
        bf8 s1 = succ_cb[size_t(cid1) * 32u + lane];
        float d1 = simd_sum(dot(qlo, float4(s1.lo)) + dot(qhi, float4(s1.hi)));
        if (lane == 0u) {
            float raw = top16_v[pos * 16u + k1] + d1;
            tg_scores[k1] = (p.softcap > 0.0f) ? (p.softcap * metal::precise::tanh(raw / p.softcap)) : raw;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float sc[16];
            int   id[16];
            float ms = -INFINITY;
            for (uint k = 0u; k < 16u; ++k) {
                sc[k] = tg_scores[k];
                id[k] = top16_i[pos * 16u + k];
                ms = max(ms, sc[k]);
            }
            float q[16];
            float sum_q = 0.0f;
            for (uint k = 0u; k < 16u; ++k) {
                q[k] = metal::exp((sc[k] - ms) * p.inv_temp);
                sum_q += q[k];
            }
            float inv_sq = (sum_q > 0.0f) ? (1.0f / sum_q) : 0.0f;
            for (uint k = 0u; k < 16u; ++k) q[k] *= inv_sq;

            // Sort (q, id) descending (16 elements -> insertion sort!)
            for (uint i = 1u; i < 16u; ++i) {
                float vq = q[i];
                int   vi = id[i];
                int j = int(i) - 1;
                while (j >= 0 && (q[j] < vq || (q[j] == vq && id[j] > vi))) {
                    q[j + 1]  = q[j];
                    id[j + 1] = id[j];
                    --j;
                }
                q[j + 1]  = vq;
                id[j + 1] = vi;
            }

            // Apply exact top_p truncation & renormalize
            float cum = 0.0f;
            uint keep = 0u;
            for (uint k = 0u; k < 16u; ++k) {
                cum += q[k];
                keep = k + 1u;
                if (cum >= p.top_p) break;
            }
            float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
            for (uint k = 0u; k < 16u; ++k) {
                q[k] = (k < keep) ? (q[k] * inv_cum) : 0.0f;
                draft_q_ids[pos * 16u + k]   = id[k];
                draft_q_probs[pos * 16u + k] = q[k];
            }

            // Deterministic splitmix64 uniform in [0, 1)
            ulong z = (ulong(p.rng_hi) << 32) | ulong(p.rng_lo);
            z += (ulong(pos) + 1ul) * 0x9e3779b97f4a7c15ul;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
            z = z ^ (z >> 31);
            float u = float(z >> 40) * (1.0f / 16777216.0f);

            uint sel = keep - 1u;
            float acc_u = 0.0f;
            for (uint k = 0u; k < keep; ++k) {
                acc_u += q[k];
                if (u < acc_u) { sel = k; break; }
            }
            tg_prev = id[sel];
            draft_toks[pos + 1u] = id[sel];
            // Also compute un-tempered top-1 confidence for optional adaptive length
            float z1 = 0.0f;
            for (uint k = 0u; k < 16u; ++k) z1 += metal::exp(sc[k] - ms);
            draft_conf[pos] = (z1 > 0.0f) ? (1.0f / z1) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Experiment D2: Symmetric Group-32 Q8_0 DFlash2 Backbone + Fused Conv KP+Pre
//                + Batched 5-Layer Context KV (1.88x less DRAM + -18 barriers!)
// ============================================================================

// Experiment D6: 4-Warp Intra-TG Split-K BK=32 FP16-MMA Q8_0 GEMM for 1 <= T <= 8!
// ONLY 5.25 KB TG mem (5 TGs/core = 20 warps/core vs 12 warps/core!), ZERO TG barriers inside K-loop!
// W_q8: [N, K/16] uint4 (= [N, K/8] uint2, each uint2 = 8 int8), W_sc: [N, K/32] half
// Grid: (N / 8, 1, 1), TG: 128
kernel void dflash2_gemm_t8_q8(
    device const bf8*           X     [[buffer(0)]], // [T, K/8] bf8
    device const uint4*         W_q8  [[buffer(1)]], // [N, K/16] uint4
    device const half*          W_sc  [[buffer(2)]], // [N, K/32] half
    device ushort*              Y_out [[buffer(3)]], // [T, N] BF16
    constant DFlash2GemmParams& p     [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint row_base = tgid * 8u;
    if (row_base >= p.N) return;
    constexpr uint LDX = 12u;
    constexpr uint LDW = 36u;
    uint k8  = p.K >> 3;
    uint k32 = p.K >> 5;

    uint xm  = lane >> 2;      // 0..7 (all 8 tokens!)
    uint xq  = lane & 3u;      // 0..3 (4 x bf8 = 32 K!)
    uint xk8 = xq * 8u;
    device const bf8* xp = X + size_t(min(xm, p.T - 1u)) * k8;

    uint wr8 = lane >> 2;      // 0..7 (all 8 W rows!)
    uint wq4 = lane & 3u;      // 0..3 (4 x uint2 = 32 int8 = 32B coalesced!)
    device const uint2* wqp = (device const uint2*)W_q8 + size_t(row_base + wr8) * k8;
    device const half*  wsp = W_sc + size_t(row_base + wr8) * k32;

    threadgroup half Xs[4][32 * LDX]; // 3.00 KB
    threadgroup half Ws[4][8 * LDW];  // 2.25 KB -> total 5.25 KB (5 TGs/core = 20 warps/core!)

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (sg < k32) {
        bf8   xb_cur = xp[sg * 4u + xq];
        uint2 w8_cur = wqp[sg * 4u + wq4];
        half  sc_cur = wsp[sg];

        for (uint kb = sg; kb < k32; kb += 4u) {
            half4 xlo = half4(xb_cur.lo), xhi = half4(xb_cur.hi);
            Xs[sg][(xk8 + 0u) * LDX + xm] = xlo.x;
            Xs[sg][(xk8 + 1u) * LDX + xm] = xlo.y;
            Xs[sg][(xk8 + 2u) * LDX + xm] = xlo.z;
            Xs[sg][(xk8 + 3u) * LDX + xm] = xlo.w;
            Xs[sg][(xk8 + 4u) * LDX + xm] = xhi.x;
            Xs[sg][(xk8 + 5u) * LDX + xm] = xhi.y;
            Xs[sg][(xk8 + 6u) * LDX + xm] = xhi.z;
            Xs[sg][(xk8 + 7u) * LDX + xm] = xhi.w;

            threadgroup half* wd = &Ws[sg][wr8 * LDW + wq4 * 8u];
            *(threadgroup half4*)(wd + 0u) = half4(as_type<char4>(w8_cur.x)) * sc_cur;
            *(threadgroup half4*)(wd + 4u) = half4(as_type<char4>(w8_cur.y)) * sc_cur;

            if (kb + 4u < k32) {
                uint nkb = kb + 4u;
                xb_cur = xp[nkb * 4u + xq];
                w8_cur = wqp[nkb * 4u + wq4];
                sc_cur = wsp[nkb];
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 4u; ++kk) {
                simdgroup_half8x8 mW, mX;
                simdgroup_load(mW, &Ws[sg][kk * 8u], LDW);
                simdgroup_load(mX, &Xs[sg][(kk * 8u) * LDX], LDX);
                simdgroup_multiply_accumulate(acc, mW, mX, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* Cs_sg = (threadgroup float*)&Ws[sg][0];
    simdgroup_store(acc, Cs_sg, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint lr = tid >> 3;
        uint m  = tid & 7u;
        if (m < p.T) {
            float sum = ((threadgroup float*)&Ws[0][0])[tid]
                      + ((threadgroup float*)&Ws[1][0])[tid]
                      + ((threadgroup float*)&Ws[2][0])[tid]
                      + ((threadgroup float*)&Ws[3][0])[tid];
            Y_out[size_t(m) * p.N + (row_base + lr)] = f32_to_bf16(sum);
        }
    }
}

// P7a: High-Throughput Prefill T > 8 Q8_0 GEMM (BM=64, BN=64, BK=32, TG=256 = 4x2 warps, LDB=70, zero-Cs!)
// All 256 threads load X & dequant W_q8 in parallel (3 TGs/core = 24 warps/core, ~2x faster df2_ctx!)
// Grid: (N / 64, (T + 63) / 64, 1), TG: 256
kernel void dflash2_gemm_prefill_q8(
    device const bf8*           X     [[buffer(0)]], // [T, K/8] bf8
    device const uint4*         W_q8  [[buffer(1)]], // [N, K/16] uint4 -> cast uint2 [N, K/8]
    device const half*          W_sc  [[buffer(2)]], // [N, K/32] half
    device ushort*              Y_out [[buffer(3)]], // [T, N] BF16
    constant DFlash2GemmParams& p     [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],     // x = n_tile, y = m_tile
    uint  tid  [[thread_index_in_threadgroup]],      // 0..255
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..7
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, LDX = 36u, LDW = 70u;
    uint m_base = tgid.y * BM;
    uint n_base = tgid.x * BN;
    if (m_base >= p.T || n_base >= p.N) return;

    threadgroup half Xs[BM * LDX];  // 4.61 KB
    threadgroup half Ws[32u * LDW]; // 4.48 KB -> 9.09 KB total (3 TGs/core!)

    uint k8  = p.K >> 3;
    uint k32 = p.K >> 5;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 32u;

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2;         // 0..63 (row in BM=64 and BN=64!)
    uint c4 = tid & 3u;        // 0..3  (4 x 8 = 32 K!)
    uint kb = c4 * 8u;
    uint m_g = min(m_base + r, p.T - 1u);
    uint n_g = min(n_base + r, p.N - 1u);
    device const bf8*   xp = X + size_t(m_g) * k8;
    device const uint2* wp = ((device const uint2*)W_q8) + size_t(n_g) * k8;
    device const half*  sp = W_sc + size_t(n_g) * k32;

    for (uint g = 0u; g < k32; ++g) {
        bf8 xb = xp[g * 4u + c4];
        *(threadgroup half4*)(&Xs[r * LDX + kb + 0u]) = half4(xb.lo);
        *(threadgroup half4*)(&Xs[r * LDX + kb + 4u]) = half4(xb.hi);

        uint2 w8 = wp[g * 4u + c4];
        half  sc = sp[g];
        half4 h0 = half4(as_type<char4>(w8.x)) * sc;
        half4 h1 = half4(as_type<char4>(w8.y)) * sc;
        Ws[(kb + 0u) * LDW + r] = h0.x; Ws[(kb + 1u) * LDW + r] = h0.y;
        Ws[(kb + 2u) * LDW + r] = h0.z; Ws[(kb + 3u) * LDW + r] = h0.w;
        Ws[(kb + 4u) * LDW + r] = h1.x; Ws[(kb + 5u) * LDW + r] = h1.y;
        Ws[(kb + 6u) * LDW + r] = h1.z; Ws[(kb + 7u) * LDW + r] = h1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &Xs[(sg_m + 0u) * LDX + kk], LDX);
            simdgroup_load(a1, &Xs[(sg_m + 8u) * LDX + kk], LDX);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Ws[kk * LDW + (sg_n + j * 8u)], LDW);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (g + 1u < k32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m_base + sg_m + i * 8u + fm;
        if (gr < p.T) {
            size_t row_off = size_t(gr) * p.N + n_base;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                if (n_base + lc + 1u < p.N) {
                    *(device ushort2*)(&Y_out[row_off + lc]) = ushort2(
                        f32_to_bf16(C[i][j].thread_elements()[0]),
                        f32_to_bf16(C[i][j].thread_elements()[1]));
                } else if (n_base + lc < p.N) {
                    Y_out[row_off + lc] = f32_to_bf16(C[i][j].thread_elements()[0]);
                }
            }
        }
    }
}

// Q8_0 Fused Gate + Up + Standard SiLU SwiGLU for intermediate_size = 6912! (33.8 MB vs 63.6 MB!)
// Grid: (6912 / 16 = 432, 1, 1), TG: 128
kernel void dflash2_mlp_gate_up_swiglu_q8(
    device const bf8*   X         [[buffer(0)]], // [8, 288] bf8
    device const uint4* W_gate_q8 [[buffer(1)]], // [6912, 144] uint4
    device const half*  W_gate_sc [[buffer(2)]], // [6912, 72] half
    device const uint4* W_up_q8   [[buffer(3)]], // [6912, 144] uint4
    device const half*  W_up_sc   [[buffer(4)]], // [6912, 72] half
    device ushort*      Y_out     [[buffer(5)]], // [8, 6912] BF16
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint LDX = 12u;
    constexpr uint LDW = 68u;
    uint pair_grp = sg >> 1;      // 0 or 1
    uint is_up    = sg & 1u;      // 0=gate, 1=up
    uint row_base = tgid * 16u + pair_grp * 8u;

    threadgroup half Xs[64 * LDX];     // 1.50 KB (shared across all 4 warps!)
    threadgroup half Ws[4][8 * LDW];   // 4.35 KB

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint wr8 = lane >> 2;
    uint wq4 = lane & 3u;
    uint wg2 = wq4 >> 1;
    device const uint4* wqp = (is_up ? W_up_q8 : W_gate_q8) + size_t(row_base + wr8) * 144u;
    device const half*  wsp = (is_up ? W_up_sc : W_gate_sc) + size_t(row_base + wr8) * 72u;

    uint xm_tok = tid >> 3;
    uint xq     = tid & 7u;
    uint xk8    = xq * 8u;
    device const bf8* xp = X + size_t(xm_tok) * 288u;

    uint4 w16_cur = wqp[wq4];
    half  sc_cur  = wsp[wg2];
    bf8   xb_cur;
    if (tid < 64u) xb_cur = xp[xq];

    for (uint kb = 0u; kb < 36u; ++kb) {
        if (tid < 64u) {
            half4 xlo = half4(xb_cur.lo), xhi = half4(xb_cur.hi);
            Xs[(xk8 + 0u) * LDX + xm_tok] = xlo.x;
            Xs[(xk8 + 1u) * LDX + xm_tok] = xlo.y;
            Xs[(xk8 + 2u) * LDX + xm_tok] = xlo.z;
            Xs[(xk8 + 3u) * LDX + xm_tok] = xlo.w;
            Xs[(xk8 + 4u) * LDX + xm_tok] = xhi.x;
            Xs[(xk8 + 5u) * LDX + xm_tok] = xhi.y;
            Xs[(xk8 + 6u) * LDX + xm_tok] = xhi.z;
            Xs[(xk8 + 7u) * LDX + xm_tok] = xhi.w;
        }
        threadgroup half* wd = &Ws[sg][wr8 * LDW + wq4 * 16u];
        *(threadgroup half4*)(wd +  0u) = half4(as_type<char4>(w16_cur.x)) * sc_cur;
        *(threadgroup half4*)(wd +  4u) = half4(as_type<char4>(w16_cur.y)) * sc_cur;
        *(threadgroup half4*)(wd +  8u) = half4(as_type<char4>(w16_cur.z)) * sc_cur;
        *(threadgroup half4*)(wd + 12u) = half4(as_type<char4>(w16_cur.w)) * sc_cur;

        if (kb + 1u < 36u) {
            uint nkb = kb + 1u;
            w16_cur = wqp[nkb * 4u + wq4];
            sc_cur  = wsp[nkb * 2u + wg2];
            if (tid < 64u) xb_cur = xp[nkb * 8u + xq];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, &Ws[sg][kk * 8u], LDW);
            simdgroup_load(mX, &Xs[(kk * 8u) * LDX], LDX);
            simdgroup_multiply_accumulate(acc, mW, mX, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs_sg = (threadgroup float*)&Ws[sg][0];
    simdgroup_store(acc, Cs_sg, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = tid >> 3;
    uint m     = tid & 7u;
    uint pg    = out_r >> 3;
    uint lr    = out_r & 7u;
    threadgroup float* Cg = (threadgroup float*)&Ws[pg * 2u + 0u][0];
    threadgroup float* Cu = (threadgroup float*)&Ws[pg * 2u + 1u][0];
    float g = bf16_to_f32(f32_to_bf16(Cg[lr * 8u + m]));
    float u = bf16_to_f32(f32_to_bf16(Cu[lr * 8u + m]));
    Y_out[size_t(m) * 6912u + (tgid * 16u + out_r)] = f32_to_bf16((g * fast_sigmoid(g)) * u);
}

// Experiment D4b: Hardware FP16-MMA FUSED kernel_projection[144, 4, 2304] + 2-tap Pre-Conv!
// Processes 2 consecutive groups (8 rows) per TG with 4-warp split-K simdgroup_half8x8!
// Grid: (72, 1, 1), TG: 128
kernel void dflash2_fused_conv_kp_pre(
    device const bf8*    x_in        [[buffer(0)]], // [8, 288] bf8
    device const bf8*    kp_reord    [[buffer(1)]], // [144, 4, 288] bf8 (pre-reordered by group!)
    device const ushort* base_kernel [[buffer(2)]], // [4, 2304] BF16
    device ushort*       dyn_out     [[buffer(3)]], // [8, 576] BF16 (writes mode=1 @288+g, @432+g!)
    device ushort*       x_out       [[buffer(4)]], // [8, 2304] BF16
    uint tgid [[threadgroup_position_in_grid]],     // 0..71 (groups g0 = tgid*2, g1 = tgid*2+1)
    uint tid  [[thread_index_in_threadgroup]],      // 0..127
    uint lane [[thread_index_in_simdgroup]],        // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]    // 0..3
) {
    constexpr uint LDX = 12u;
    constexpr uint LDW = 68u;
    uint row_base = tgid * 8u; // 8 rows = 2 groups x 4 rows!
    uint r4 = lane >> 3;
    uint q8 = lane & 7u;
    uint xk8 = q8 * 8u;

    device const bf8* wp0 = kp_reord + size_t(row_base + r4) * 288u;
    device const bf8* wp1 = kp_reord + size_t(row_base + r4 + 4u) * 288u;
    device const bf8* xp0 = x_in + size_t(r4) * 288u;
    device const bf8* xp1 = x_in + size_t(r4 + 4u) * 288u;

    threadgroup half Xs[4][64 * LDX];
    threadgroup half Ws[4][8 * LDW];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_start = sg * 8u;
    bf8 xb0_cur = xp0[k_start + q8];
    bf8 xb1_cur = xp1[k_start + q8];
    bf8 wb0_cur = wp0[k_start + q8];
    bf8 wb1_cur = wp1[k_start + q8];

    for (uint k0 = k_start; k0 < 288u; k0 += 32u) {
        half4 x0l = half4(xb0_cur.lo), x0h = half4(xb0_cur.hi);
        half4 x1l = half4(xb1_cur.lo), x1h = half4(xb1_cur.hi);
        Xs[sg][(xk8 + 0u) * LDX + r4]      = x0l.x; Xs[sg][(xk8 + 0u) * LDX + r4 + 4u] = x1l.x;
        Xs[sg][(xk8 + 1u) * LDX + r4]      = x0l.y; Xs[sg][(xk8 + 1u) * LDX + r4 + 4u] = x1l.y;
        Xs[sg][(xk8 + 2u) * LDX + r4]      = x0l.z; Xs[sg][(xk8 + 2u) * LDX + r4 + 4u] = x1l.z;
        Xs[sg][(xk8 + 3u) * LDX + r4]      = x0l.w; Xs[sg][(xk8 + 3u) * LDX + r4 + 4u] = x1l.w;
        Xs[sg][(xk8 + 4u) * LDX + r4]      = x0h.x; Xs[sg][(xk8 + 4u) * LDX + r4 + 4u] = x1h.x;
        Xs[sg][(xk8 + 5u) * LDX + r4]      = x0h.y; Xs[sg][(xk8 + 5u) * LDX + r4 + 4u] = x1h.y;
        Xs[sg][(xk8 + 6u) * LDX + r4]      = x0h.z; Xs[sg][(xk8 + 6u) * LDX + r4 + 4u] = x1h.z;
        Xs[sg][(xk8 + 7u) * LDX + r4]      = x0h.w; Xs[sg][(xk8 + 7u) * LDX + r4 + 4u] = x1h.w;

        *(threadgroup half4*)(&Ws[sg][(r4 + 0u) * LDW + q8 * 8u + 0u]) = half4(wb0_cur.lo);
        *(threadgroup half4*)(&Ws[sg][(r4 + 0u) * LDW + q8 * 8u + 4u]) = half4(wb0_cur.hi);
        *(threadgroup half4*)(&Ws[sg][(r4 + 4u) * LDW + q8 * 8u + 0u]) = half4(wb1_cur.lo);
        *(threadgroup half4*)(&Ws[sg][(r4 + 4u) * LDW + q8 * 8u + 4u]) = half4(wb1_cur.hi);

        if (k0 + 32u < 288u) {
            uint nk = k0 + 32u + q8;
            xb0_cur = xp0[nk]; xb1_cur = xp1[nk];
            wb0_cur = wp0[nk]; wb1_cur = wp1[nk];
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 mW, mX;
            simdgroup_load(mW, &Ws[sg][kk * 8u], LDW);
            simdgroup_load(mX, &Xs[sg][(kk * 8u) * LDX], LDX);
            simdgroup_multiply_accumulate(acc, mW, mX, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs_sg = (threadgroup float*)&Ws[sg][0];
    simdgroup_store(acc, Cs_sg, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_d[2][2][8]; // [gi=0..1][off=0..1][m=0..7]
    if (tid < 64u) {
        uint lr = tid >> 3; // 0..7
        uint m  = tid & 7u; // 0..7
        float sum = ((threadgroup float*)&Ws[0][0])[tid]
                  + ((threadgroup float*)&Ws[1][0])[tid]
                  + ((threadgroup float*)&Ws[2][0])[tid]
                  + ((threadgroup float*)&Ws[3][0])[tid];
        uint gi  = lr >> 2; // 0 or 1
        uint sub = lr & 3u; // 0..3 (mode*2 + off)
        uint g   = tgid * 2u + gi;
        if (sub < 2u) {
            tg_d[gi][sub][m] = bf16_to_f32(f32_to_bf16(sum));
        } else {
            dyn_out[size_t(m) * 576u + sub * 144u + g] = f32_to_bf16(sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pre-conv for BOTH groups g0 and g1 (128 threads x 2 groups = 256 elements)!
    uint m = tid >> 4;   // 0..7
    uint c = tid & 15u;  // 0..15
    device const ushort* xs = (device const ushort*)x_in;
    #pragma unroll
    for (uint gi = 0u; gi < 2u; ++gi) {
        uint g  = tgid * 2u + gi;
        uint ch = g * 16u + c;
        float b0 = bf16_to_f32(base_kernel[0u * 2304u + ch]);
        float x0 = bf16_to_f32(xs[m * 2304u + ch]);
        float out_v = (b0 + tg_d[gi][0][m]) * x0;
        if (m > 0u) {
            float b1 = bf16_to_f32(base_kernel[1u * 2304u + ch]);
            float x1 = bf16_to_f32(xs[(m - 1u) * 2304u + ch]);
            out_v += (b1 + tg_d[gi][1][m]) * x1;
        }
        x_out[m * 2304u + ch] = f32_to_bf16(out_v);
    }
}

// Batched 5-Layer Context K-Norm + Split-Half RoPE (theta = 10000.0) -> Contiguous [5, 8, 2048, 128] Ring Cache!
// Deletes 4 sequential kernel launches on every decode & prefill step!
// Grid: (8, T, 5), TG: 64
kernel void dflash2_ctx_knorm_rope_all5(
    device const ushort*       kv_raw_all [[buffer(0)]], // [T, 5 * 2048] BF16 (layer i @ i*2048!)
    device const ushort*       k_norm_all [[buffer(1)]], // [5, 128] BF16
    device ushort*             k_cache    [[buffer(2)]], // [5, 8, 2048, 128] BF16
    device ushort*             v_cache    [[buffer(3)]], // [5, 8, 2048, 128] BF16
    constant DFlash2CtxKvParams& p        [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],         // x = kvh(0..7), y = t(0..T-1), z = layer(0..4)
    uint  d    [[thread_index_in_threadgroup]],          // 0..63
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x, t = tgid.y, lay = tgid.z;
    device const ushort* kr = kv_raw_all + size_t(t) * 10240u + lay * 2048u + h * 128u;
    device const ushort* vr = kv_raw_all + size_t(t) * 10240u + lay * 2048u + 1024u + h * 128u;
    device const ushort* kn = k_norm_all + lay * 128u;

    float k0 = bf16_to_f32(kr[d]);
    float k1 = bf16_to_f32(kr[d + 64u]);
    float ss = simd_sum(k0 * k0 + k1 * k1);
    threadgroup float sbuf[2];
    if (lane == 0u) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt((sbuf[0] + sbuf[1]) * (1.0f / 128.0f) + p.eps);

    float x0 = bf16_to_f32(f32_to_bf16(k0 * inv * bf16_to_f32(kn[d])));
    float x1 = bf16_to_f32(f32_to_bf16(k1 * inv * bf16_to_f32(kn[d + 64u])));

    uint pos = p.kv_offset + t;
    float inv_freq = metal::exp(-float(2u * d) * (9.210340371976184f / 128.0f));
    float ang = float(pos) * inv_freq;
    float cs  = metal::cos(ang);
    float sn  = metal::sin(ang);

    float y0 = x0 * cs - x1 * sn;
    float y1 = x1 * cs + x0 * sn;

    uint slot = pos & (p.kv_cap - 1u);
    size_t dst = ((size_t(lay) * 8u + h) * p.kv_cap + slot) * 128u;
    k_cache[dst + d]       = f32_to_bf16(y0);
    k_cache[dst + d + 64u] = f32_to_bf16(y1);
    v_cache[dst + d]       = vr[d];
    v_cache[dst + d + 64u] = vr[d + 64u];
}
