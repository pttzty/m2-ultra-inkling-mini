// ============================================================================
// SPRINT 4B: Native Metal DSpark MTP Drafter (Inkling-2-Mini)
// 3-Layer Bidirectional Draft Transformer (DFlare Fusion + SWA/Global KV + RoPE)
// + Screened Affine-Q4 Draft LM Head (512x8 = 4096 Shortlist)
// + Exact Folded BF16 RNN-Markov Head (All in 1 single Command Buffer!)
// ============================================================================

struct DSparkCtxKvParams {
    uint T;
    uint kv_offset;
    uint kv_cap;
    uint is_local;
    float eps;
};

struct DSparkAttnParams {
    uint kv_len;     // total persistent context tokens stored (draft_kv_pos[layer])
    uint kv_cap;     // 2048 for SWA, max_seq_len for Global
    uint is_local;   // 1 for layers 0 & 2 (window=1024), 0 for layer 1
    uint window;     // 1024
    uint num_splits; // split-KV factor
    float scale;     // 1 / sqrt(128)
};

struct DSparkMixParams {
    float a0, a1, a2, a3; // BF16-rounded softmax(fuse_weight)[row]
    float eps;
};

struct DSparkScreenParams {
    uint V;         // 200058
    uint count;     // 1..7 draft tokens
    uint slice_len; // 391 (512 slices * 391 >= 200058)
};

// ----------------------------------------------------------------------------
// 0. One-Time Load-Time GPU Folding of Markov Head:
//    fold_w[V, 256] (BF16) = w_unembed[V, 2304] @ hidden_out_w[2304, 256]
//    fold_b[V]      (FP32) = w_unembed[V, 2304] @ hidden_out_b[2304]
// ----------------------------------------------------------------------------

// Grid: ((V + 7) / 8, 8, 1), TG: 256 (8 sgs = 8 vocab rows/TG, 32 lanes = 32 rank cols)
kernel void dspark_fold_markov_weight(
    device const ushort* w_unembed    [[buffer(0)]], // [V, 2304] BF16
    device const ushort* hidden_out_w [[buffer(1)]], // [2304, 256] BF16
    device ushort*       fold_w       [[buffer(2)]], // [V, 256] BF16
    constant uint&       V            [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint v = tgid.x * 8 + sg;
    if (v >= V) return;
    uint r = tgid.y * 32 + lane;
    device const ushort* wu = w_unembed + size_t(v) * 2304;
    float acc = 0.0f;
    for (uint d = 0; d < 2304; d += 4) {
        ushort4 u4 = *(device const ushort4*)(wu + d);
        acc += bf16_to_f32(u4.x) * bf16_to_f32(hidden_out_w[(d + 0) * 256 + r]);
        acc += bf16_to_f32(u4.y) * bf16_to_f32(hidden_out_w[(d + 1) * 256 + r]);
        acc += bf16_to_f32(u4.z) * bf16_to_f32(hidden_out_w[(d + 2) * 256 + r]);
        acc += bf16_to_f32(u4.w) * bf16_to_f32(hidden_out_w[(d + 3) * 256 + r]);
    }
    fold_w[size_t(v) * 256 + r] = f32_to_bf16(acc);
}

// Grid: ((V + 3) / 4, 1, 1), TG: 128 (4 sgs = 4 vocab rows/TG)
kernel void dspark_fold_markov_bias(
    device const bf8*    w_unembed    [[buffer(0)]], // [V, 288] bf8
    device const bf8*    hidden_out_b [[buffer(1)]], // [288] bf8
    device float*        fold_b       [[buffer(2)]], // [V] FP32 (rounded via BF16 to match dspark.py!)
    constant uint&       V            [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint v = tgid * 4 + sg;
    if (v >= V) return;
    device const bf8* wu = w_unembed + size_t(v) * 288;
    float acc = 0.0f;
    for (uint i = lane; i < 288; i += 32) {
        bf8 w = wu[i];
        bf8 b = hidden_out_b[i];
        acc += dot(float4(w.lo), float4(b.lo)) + dot(float4(w.hi), float4(b.hi));
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        fold_b[v] = bf16_to_f32(f32_to_bf16(acc));
    }
}

// ----------------------------------------------------------------------------
// 1. DFlare Layer-Wise Feature Fusion + RMSNorm
//    mix(hidden[T, 4, 2304], row) -> ctx[T, 2304] BF16
//    Grid: (T, 1, 1), TG: 288 threads (288 * 8 = 2304, register-resident!)
// ----------------------------------------------------------------------------
kernel void dspark_mix_dflare_norm(
    device const bf8*       hidden      [[buffer(0)]], // [T, 4, 288] bf8
    device const bf8*       dflare_norm [[buffer(1)]], // [288] bf8
    device bf8*             out_ctx     [[buffer(2)]], // [T, 288] bf8
    constant DSparkMixParams& p         [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    size_t base = size_t(t) * 4 * 288 + tid;
    bf8 h0 = hidden[base + 0 * 288];
    bf8 h1 = hidden[base + 1 * 288];
    bf8 h2 = hidden[base + 2 * 288];
    bf8 h3 = hidden[base + 3 * 288];

    float4 mlo = float4(h0.lo) * p.a0 + float4(h1.lo) * p.a1 + float4(h2.lo) * p.a2 + float4(h3.lo) * p.a3;
    float4 mhi = float4(h0.hi) * p.a0 + float4(h1.hi) * p.a1 + float4(h2.hi) * p.a2 + float4(h3.hi) * p.a3;

    float ss = simd_sum(dot(mlo, mlo) + dot(mhi, mhi));
    threadgroup float sbuf[9];
    if (lane == 0) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                  + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];

    bf8 wn = dflare_norm[tid];
    bf8 res;
    res.lo = bfloat4((mlo * inv) * float4(wn.lo));
    res.hi = bfloat4((mhi * inv) * float4(wn.hi));
    out_ctx[size_t(t) * 288 + tid] = res;
}

// ----------------------------------------------------------------------------
// 2. Context KV Projection (T <= 8 weight-reusing) + k_norm_ctx + Split-Half RoPE -> KV Cache
// ----------------------------------------------------------------------------

// Grid: (2048 / 4 = 512, 1, 1), TG: 128 (4 rows/TG, reads w_kv_ctx ONCE for T <= 8!)
kernel void dspark_ctx_kv_proj_small(
    device const bf8* X        [[buffer(0)]], // [T, 288] bf8
    device const bf8* w_kv_ctx [[buffer(1)]], // [2048, 288] bf8 (0..1023=K, 1024..2047=V)
    device ushort*    Y_out    [[buffer(2)]], // [T, 2048] BF16
    constant uint&    T        [[buffer(3)]], // 1..8
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 4 + sg;
    device const bf8* wp = w_kv_ctx + size_t(row) * 288;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint i = lane; i < 288; i += 32) {
        bf8 wb = wp[i];
        float4 wlo = float4(wb.lo), whi = float4(wb.hi);
        { bf8 xb = X[0u * 288 + i]; a0 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
        if (T > 1) { bf8 xb = X[1u * 288 + i]; a1 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
        if (T > 2) { bf8 xb = X[2u * 288 + i]; a2 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
        if (T > 3) { bf8 xb = X[3u * 288 + i]; a3 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
        if (T > 4) { bf8 xb = X[4u * 288 + i]; a4 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
        if (T > 5) { bf8 xb = X[5u * 288 + i]; a5 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
        if (T > 6) { bf8 xb = X[6u * 288 + i]; a6 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
        if (T > 7) { bf8 xb = X[7u * 288 + i]; a7 += dot(float4(xb.lo), wlo) + dot(float4(xb.hi), whi); }
    }
    a0 = simd_sum(a0); if (lane == 0) Y_out[0u * 2048 + row] = f32_to_bf16(a0);
    if (T > 1) { a1 = simd_sum(a1); if (lane == 0) Y_out[1u * 2048 + row] = f32_to_bf16(a1); }
    if (T > 2) { a2 = simd_sum(a2); if (lane == 0) Y_out[2u * 2048 + row] = f32_to_bf16(a2); }
    if (T > 3) { a3 = simd_sum(a3); if (lane == 0) Y_out[3u * 2048 + row] = f32_to_bf16(a3); }
    if (T > 4) { a4 = simd_sum(a4); if (lane == 0) Y_out[4u * 2048 + row] = f32_to_bf16(a4); }
    if (T > 5) { a5 = simd_sum(a5); if (lane == 0) Y_out[5u * 2048 + row] = f32_to_bf16(a5); }
    if (T > 6) { a6 = simd_sum(a6); if (lane == 0) Y_out[6u * 2048 + row] = f32_to_bf16(a6); }
    if (T > 7) { a7 = simd_sum(a7); if (lane == 0) Y_out[7u * 2048 + row] = f32_to_bf16(a7); }
}

// Applies k_norm_ctx (RMSNorm(128)) + Split-Half RoPE (theta=1e6) and writes K/V to draft KV cache!
// Grid: (8, T, 1), TG: 64 threads (thread d handles pair (d, d+64)!)
kernel void dspark_ctx_knorm_rope_write(
    device const ushort* kv_raw     [[buffer(0)]], // [T, 2048] BF16 (0..1023=K, 1024..2047=V)
    device const ushort* k_norm_w   [[buffer(1)]], // [128] BF16
    device ushort*       k_cache    [[buffer(2)]], // [8, kv_cap, 128] BF16
    device ushort*       v_cache    [[buffer(3)]], // [8, kv_cap, 128] BF16
    constant DSparkCtxKvParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],   // x = kvh(0..7), y = t(0..T-1)
    uint  d    [[thread_index_in_threadgroup]],    // 0..63
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x, t = tgid.y;
    device const ushort* kr = kv_raw + size_t(t) * 2048 + h * 128;
    device const ushort* vr = kv_raw + size_t(t) * 2048 + 1024 + h * 128;

    float k0 = bf16_to_f32(kr[d]);
    float k1 = bf16_to_f32(kr[d + 64]);
    float ss = simd_sum(k0 * k0 + k1 * k1);
    threadgroup float sbuf[2];
    if (lane == 0) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt((sbuf[0] + sbuf[1]) * (1.0f / 128.0f) + p.eps);

    float x0 = bf16_to_f32(f32_to_bf16(k0 * inv * bf16_to_f32(k_norm_w[d])));
    float x1 = bf16_to_f32(f32_to_bf16(k1 * inv * bf16_to_f32(k_norm_w[d + 64])));

    uint pos  = p.kv_offset + t;
    float inv_freq = metal::exp(-float(2 * d) * (13.815510557964274f / 128.0f)); // ln(1e6) = 13.815510558
    float ang = float(pos) * inv_freq;
    float cs  = metal::cos(ang);
    float sn  = metal::sin(ang);

    float y0 = x0 * cs - x1 * sn;
    float y1 = x1 * cs + x0 * sn;

    uint slot = p.is_local ? (pos & (p.kv_cap - 1)) : pos;
    size_t dst = (size_t(h) * p.kv_cap + slot) * 128;
    k_cache[dst + d]      = f32_to_bf16(y0);
    k_cache[dst + d + 64] = f32_to_bf16(y1);
    v_cache[dst + d]      = vr[d];
    v_cache[dst + d + 64] = vr[d + 64];
}

// ----------------------------------------------------------------------------
// 3. Draft Block-8 Setup, Fused Add+RMSNorm, Weight-Reusing Block-8 GEMMs, RoPE, Bidir Attention
// ----------------------------------------------------------------------------

// Build x[8, 2304] BF16: row 0 = embed_norm(embed(anchor)), rows 1..7 = mask_embed!
// Grid: (8, 1, 1), TG: 288 threads.
kernel void dspark_embed_block8(
    device const bf8* w_embed      [[buffer(0)]], // [V_pad, 288] bf8
    device const bf8* w_embed_norm [[buffer(1)]], // [288] bf8
    device const bf8* mask_embed   [[buffer(2)]], // [288] bf8
    device bf8*       x_out        [[buffer(3)]], // [8, 288] bf8
    constant int&     anchor_tok   [[buffer(4)]],
    constant float&   eps          [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (m > 0) {
        x_out[size_t(m) * 288 + tid] = mask_embed[tid];
        return;
    }
    bf8 eb = w_embed[size_t(anchor_tok) * 288 + tid];
    float4 elo = float4(eb.lo), ehi = float4(eb.hi);
    float ss = simd_sum(dot(elo, elo) + dot(ehi, ehi));
    threadgroup float sbuf[9];
    if (lane == 0) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                  + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    bf8 wn = w_embed_norm[tid];
    bf8 res;
    res.lo = bfloat4((elo * inv) * float4(wn.lo));
    res.hi = bfloat4((ehi * inv) * float4(wn.hi));
    x_out[tid] = res;
}

// Fused (optional) FP32 residual add + BF16 residual store + RMSNorm for 8 block tokens!
// Grid: (8, 1, 1), TG: 288 threads.
kernel void dspark_add_rmsnorm_block8(
    device const bf8* x_in      [[buffer(0)]], // [8, 288] bf8
    device bf8*       residual  [[buffer(1)]], // [8, 288] bf8 (in/out)
    device const bf8* w_norm    [[buffer(2)]], // [288] bf8
    device bf8*       norm_out  [[buffer(3)]], // [8, 288] bf8
    constant uint&    add_res   [[buffer(4)]], // 0 for first norm, 1 for all others
    constant float&   eps       [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    bf8 xb = x_in[size_t(m) * 288 + tid];
    float4 slo = float4(xb.lo), shi = float4(xb.hi);
    if (add_res != 0) {
        bf8 rb = residual[size_t(m) * 288 + tid];
        slo += float4(rb.lo);
        shi += float4(rb.hi);
    }
    bf8 r_out;
    r_out.lo = bfloat4(slo);
    r_out.hi = bfloat4(shi);
    residual[size_t(m) * 288 + tid] = r_out;

    float ss = simd_sum(dot(slo, slo) + dot(shi, shi));
    threadgroup float sbuf[9];
    if (lane == 0) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                  + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];

    bf8 wn = w_norm[tid];
    bf8 n_out;
    n_out.lo = bfloat4((slo * inv) * float4(wn.lo));
    n_out.hi = bfloat4((shi * inv) * float4(wn.hi));
    norm_out[size_t(m) * 288 + tid] = n_out;
}

// R6.10c: 4-Warp Intra-TG Split-K simdgroup_half8x8 -> float8x8 Block-8 BF16 GEMM (BK=64 = EXACT 128B cache-line!)
// Grid: ((N + 7) / 8, 1, 1), TG: 128 (4 warps split K 4-ways -> 19.2 warps/core on MLP_down, ZERO inner TG barriers!)
kernel void dspark_gemm_block8(
    device const bf8* X     [[buffer(0)]], // [8, K/8] bf8
    device const bf8* W     [[buffer(1)]], // [N, K/8] bf8
    device ushort*    Y_out [[buffer(2)]], // [8, N] BF16
    constant uint&    N     [[buffer(3)]],
    constant uint&    K     [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]], // 0..127
    uint lane [[thread_index_in_simdgroup]],   // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]] // 0..3
) {
    uint row_base = tgid * 8u;
    if (row_base >= N) return;
    constexpr uint LDX = 12u; // 8 halfs + 4 pad
    constexpr uint LDW = 68u; // 64 halfs + 4 pad
    uint k8 = K >> 3;         // 288, 384, or 1152 (all multiples of 32!)

    uint r4 = lane >> 3;      // 0..3
    uint q8 = lane & 7u;      // 0..7 (8 bf8 = 64 bf16 = 128B full cache line!)
    uint xk8 = q8 * 8u;
    device const bf8* wp0 = W + size_t(row_base + r4) * k8;
    device const bf8* wp1 = W + size_t(row_base + r4 + 4u) * k8;
    device const bf8* xp0 = X + size_t(r4) * k8;
    device const bf8* xp1 = X + size_t(r4 + 4u) * k8;

    // Warp-private Xs & Ws: 6.0 KB + 4.35 KB = 10.35 KB -> 3 TGs/core = 12 resident warps/core, ZERO inner TG barriers!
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
        float sum = ((threadgroup float*)&Ws[0][0])[tid]
                  + ((threadgroup float*)&Ws[1][0])[tid]
                  + ((threadgroup float*)&Ws[2][0])[tid]
                  + ((threadgroup float*)&Ws[3][0])[tid];
        Y_out[size_t(m) * N + (row_base + lr)] = f32_to_bf16(sum);
    }
}

// Hardware simdgroup_half8x8 -> float8x8 Fused Gate + Up + Standard SiLU SwiGLU (BK=64 = EXACT 128B cache-line per row!)
// Grid: (9216 / 16 = 576, 1, 1), TG: 128 (4 sgs = 16 gate/up pairs/TG, 32x X-reuse, 5.85 KB TG mem!)
kernel void dspark_mlp_gate_up_swiglu_block8(
    device const bf8* X      [[buffer(0)]], // [8, 288] bf8
    device const bf8* W_gate [[buffer(1)]], // [9216, 288] bf8
    device const bf8* W_up   [[buffer(2)]], // [9216, 288] bf8
    device ushort*    Y_out  [[buffer(3)]], // [8, 9216] BF16
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]], // 0..127
    uint lane [[thread_index_in_simdgroup]],   // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]] // 0..3
) {
    constexpr uint LDX = 12u;
    constexpr uint LDW = 68u;
    uint pair_grp = sg >> 1;      // 0 or 1
    uint is_up    = sg & 1u;      // 0=gate, 1=up
    uint row_base = tgid * 16u + pair_grp * 8u;

    threadgroup half Xs[64 * LDX];     // 1.50 KB (shared across ALL 4 sgs!)
    threadgroup half Ws[4][8 * LDW];   // 4.35 KB (total 5.85 KB -> 5 TGs/core!)

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r4 = lane >> 3;          // 0..3
    uint q8 = lane & 7u;          // 0..7 (128B full cache line per row!)
    device const bf8* Wp  = is_up ? W_up : W_gate;
    device const bf8* wp0 = Wp + size_t(row_base + r4) * 288u;
    device const bf8* wp1 = Wp + size_t(row_base + r4 + 4u) * 288u;

    uint xm_tok = tid >> 3;       // 0..7 for tid < 64
    uint xq     = tid & 7u;       // 0..7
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
    Y_out[size_t(m) * 9216u + (tgid * 16u + out_r)] = f32_to_bf16((g * fast_sigmoid(g)) * u);
}

// Q/K RMSNorm(128) + Split-Half RoPE (theta=1e6) for all 8 draft block tokens!
// Grid: (32, 8, 1) (x = 0..23 Q heads, 24..31 K heads; y = m = 0..7), TG: 64 threads.
kernel void dspark_qk_norm_rope_block8(
    device const ushort* qkv_blk   [[buffer(0)]], // [8, 5120] BF16 (Q@0, K@3072, V@4096)
    device const ushort* q_norm_w  [[buffer(1)]], // [128] BF16
    device const ushort* k_norm_w  [[buffer(2)]], // [128] BF16
    device ushort*       q_out     [[buffer(3)]], // [8, 24, 128] BF16
    device ushort*       k_out     [[buffer(4)]], // [8, 8, 128] BF16
    constant uint&       kv_offset [[buffer(5)]],
    constant float&      eps       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  d    [[thread_index_in_threadgroup]], // 0..63
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint hx = tgid.x, m = tgid.y;
    bool is_k = (hx >= 24);
    uint h = is_k ? (hx - 24) : hx;
    device const ushort* src = qkv_blk + size_t(m) * 5120 + (is_k ? 3072u : 0u) + h * 128;
    device const ushort* wn  = is_k ? k_norm_w : q_norm_w;

    float v0 = bf16_to_f32(src[d]);
    float v1 = bf16_to_f32(src[d + 64]);
    float ss = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float sbuf[2];
    if (lane == 0) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt((sbuf[0] + sbuf[1]) * (1.0f / 128.0f) + eps);

    float x0 = bf16_to_f32(f32_to_bf16(v0 * inv * bf16_to_f32(wn[d])));
    float x1 = bf16_to_f32(f32_to_bf16(v1 * inv * bf16_to_f32(wn[d + 64])));

    uint pos = kv_offset + m;
    float inv_freq = metal::exp(-float(2 * d) * (13.815510557964274f / 128.0f));
    float ang = float(pos) * inv_freq;
    float cs  = metal::cos(ang);
    float sn  = metal::sin(ang);

    float y0 = x0 * cs - x1 * sn;
    float y1 = x1 * cs + x0 * sn;

    if (!is_k) {
        size_t dst = (size_t(m) * 24 + h) * 128;
        q_out[dst + d]      = f32_to_bf16(y0);
        q_out[dst + d + 64] = f32_to_bf16(y1);
    } else {
        size_t dst = (size_t(m) * 8 + h) * 128;
        k_out[dst + d]      = f32_to_bf16(y0);
        k_out[dst + d + 64] = f32_to_bf16(y1);
    }
}

// Bidirectional FlashAttention for Draft Block-8 (NO CAUSAL MASK!)
// Attends to persistent ctx KV [k_begin..kv_len-1] + ALL 8 block KV [0..7]!
// Grid: (num_splits, 24, 8), TG: 256 (16 half-warps x 16 lanes = 128 dims!).
kernel void dspark_attn_bidir_block8(
    device const bf8*       Q_blk    [[buffer(0)]], // [8, 24, 16] bf8
    device const bf8*       K_cache  [[buffer(1)]], // [8, kv_cap, 16] bf8
    device const bf8*       V_cache  [[buffer(2)]], // [8, kv_cap, 16] bf8
    device const bf8*       K_blk    [[buffer(3)]], // [8, 8, 16] bf8
    device const bf8*       qkv_blk  [[buffer(4)]], // [8, 640] bf8 (V_blk at offset 512 bf8 = 4096 bf16!)
    device ushort*          out      [[buffer(5)]], // [8, 3072] BF16
    device float*           part_out [[buffer(6)]], // [8, 24, num_splits, 128] FP32
    device float*           part_ml  [[buffer(7)]], // [8, 24, num_splits, 2] FP32
    constant DSparkAttnParams& p     [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],    // x = split, y = h(0..23), z = m(0..7)
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint split = tgid.x, h = tgid.y, m = tgid.z;
    uint kvh   = h / 3;
    uint hw    = tid >> 4;
    uint hlane = tid & 15u;

    uint k_begin   = (p.is_local && p.kv_len > p.window) ? (p.kv_len - p.window) : 0;
    uint ctx_count = p.kv_len - k_begin;
    uint total_k   = ctx_count + 8u; // ctx + all 8 block tokens (bidirectional!)

    uint chunk   = (total_k + p.num_splits - 1) / p.num_splits;
    uint s_begin = split * chunk;
    uint s_end   = min(total_k, s_begin + chunk);

    float qscale = p.scale * LOG2E;
    bf8 qb = Q_blk[(size_t(m) * 24 + h) * 16 + hlane];
    float4 qlo = float4(qb.lo) * qscale;
    float4 qhi = float4(qb.hi) * qscale;

    device const bf8* kh = K_cache + size_t(kvh) * p.kv_cap * 16;
    device const bf8* vh = V_cache + size_t(kvh) * p.kv_cap * 16;
    uint mask_ring = p.kv_cap - 1;

    float row_max = -INFINITY, row_sum = 0.0f;
    float4 alo = float4(0.0f), ahi = float4(0.0f);

    for (uint idx = s_begin + hw; idx < s_end; idx += 16) {
        bf8 kv, vv;
        if (idx < ctx_count) {
            uint pos  = k_begin + idx;
            uint slot = p.is_local ? (pos & mask_ring) : pos;
            kv = kh[size_t(slot) * 16 + hlane];
            vv = vh[size_t(slot) * 16 + hlane];
        } else {
            uint bm = idx - ctx_count; // 0..7
            kv = K_blk[(size_t(bm) * 8 + kvh) * 16 + hlane];
            vv = qkv_blk[size_t(bm) * 640 + 512 + kvh * 16 + hlane];
        }
        float s0 = dot(qlo, float4(kv.lo)) + dot(qhi, float4(kv.hi));
        s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4);
        s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);

        float new_max = max(row_max, s0);
        float alpha = (row_max == -INFINITY) ? 0.0f : metal::exp2(row_max - new_max);
        float w0 = metal::exp2(s0 - new_max);
        row_sum = row_sum * alpha + w0;
        row_max = new_max;
        alo = alo * alpha + w0 * float4(vv.lo);
        ahi = ahi * alpha + w0 * float4(vv.hi);
    }

    threadgroup float hw_max[16], hw_sum[16], hw_acc[16][128];
    if (hlane == 0) { hw_max[hw] = row_max; hw_sum[hw] = row_sum; }
    uint dbase = hlane * 8;
    hw_acc[hw][dbase+0] = alo.x; hw_acc[hw][dbase+1] = alo.y; hw_acc[hw][dbase+2] = alo.z; hw_acc[hw][dbase+3] = alo.w;
    hw_acc[hw][dbase+4] = ahi.x; hw_acc[hw][dbase+5] = ahi.y; hw_acc[hw][dbase+6] = ahi.z; hw_acc[hw][dbase+7] = ahi.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128) {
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
            out[size_t(m) * 3072 + h * 128 + tid] = f32_to_bf16(gacc / gsum);
        } else {
            size_t base = (size_t(m) * 24 + h) * p.num_splits + split;
            part_out[base * 128 + tid] = gacc;
            if (tid == 0) {
                constexpr float LN2 = 0.6931471805599453f;
                part_ml[base * 2 + 0] = gmax * LN2;
                part_ml[base * 2 + 1] = gsum;
            }
        }
    }
}

// Grid: (24, 8, 1), TG: 128
kernel void dspark_attn_bidir_reduce(
    device const float*       part_out [[buffer(0)]],
    device const float*       part_ml  [[buffer(1)]],
    device ushort*            out      [[buffer(2)]], // [8, 3072] BF16
    constant DSparkAttnParams& p       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  d    [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, m = tgid.y;
    size_t base = (size_t(m) * 24 + h) * p.num_splits;
    float gmax = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) gmax = max(gmax, part_ml[(base + s) * 2 + 0]);
    float gsum = 0.0f, acc = 0.0f;
    for (uint s = 0; s < p.num_splits; ++s) {
        float sm = part_ml[(base + s) * 2 + 0], sl = part_ml[(base + s) * 2 + 1];
        if (sl > 0.0f) {
            float fac = metal::exp(sm - gmax);
            gsum += sl * fac;
            acc  += part_out[(base + s) * 128 + d] * fac;
        }
    }
    out[size_t(m) * 3072 + h * 128 + d] = f32_to_bf16(acc / gsum);
}

// ----------------------------------------------------------------------------
// 4. Hardware simdgroup_half8x8 -> simdgroup_float8x8 Screened Affine-Q4 Draft LM Head!
//    Pre-transposes X_draft[1..count] into X_f16_T[2304, 8] (36 KB, 100% L1/L2 resident).
//    Runs at 54 TFLOPs FP16 MMA -> 100% DRAM-bandwidth bound (~0.6 ms for ALL k=1..7!)
// ----------------------------------------------------------------------------

// Grid: (72, 1, 1), TG: 256 (32 K x 8 cols per TG -> X_f16_T[2304, 8] half!)
kernel void dspark_prep_x_f16_sum(
    device const ushort* X_bf16  [[buffer(0)]], // [8, 2304] BF16 (read rows 1..count)
    device half*         X_f16_T [[buffer(1)]], // [2304, 8] FP16 (row-major [K, 8])
    constant uint&       count   [[buffer(2)]], // 1..7
    uint tgid [[threadgroup_position_in_grid]], // 0..71
    uint tid  [[thread_index_in_threadgroup]]   // 0..255
) {
    uint k = tgid * 32 + (tid >> 3); // 0..2303
    uint c = tid & 7u;               // 0..7
    X_f16_T[size_t(k) * 8 + c] = (c < count) ? half(bf16_to_f32(X_bf16[size_t(c + 1) * 2304 + k])) : half(0.0h);
}

// Grid: (1024, 1, 1), TG: 160 (5 sgs x EXACT 5 blocks/warp = 25 blocks/slice = ZERO warp imbalance!)
// R6.10c: 256B-COALESCED BK=64 simdgroup_half8x8 -> float8x8, 5-warp balanced, 0x6400 FMA Q4 unpack, software-pipelined prefetch!
kernel void dspark_lm_head_q4_screen(
    device const half*   X_f16_T  [[buffer(0)]], // [2304, 8] FP16
    device const uint4*  W_q4     [[buffer(1)]], // [V_blks, 72, 8] uint4 (128B per g, 256B per g2!)
    device const half2*  W_sb     [[buffer(2)]], // [V_blks, 72, 8] half2(scale, bias)
    device const float*  fold_b   [[buffer(3)]], // [V] FP32
    device ushort*       cand_v   [[buffer(4)]], // [count, 4096] BF16
    device int*          cand_i   [[buffer(5)]], // [count, 4096] int32
    constant DSparkScreenParams& p [[buffer(6)]],
    uint sl   [[threadgroup_position_in_grid]],  // 0..1023
    uint tid  [[thread_index_in_threadgroup]],   // 0..159
    uint lane [[thread_index_in_simdgroup]],     // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]] // 0..4
) {
    uint v_start = sl * p.slice_len;
    if (v_start >= p.V) {
        if (tid < FC_M * 4u) {
            uint pos = tid >> 2;
            uint k   = tid & 3u;
            uint out_idx = pos * 4096u + sl * 4u + k;
            cand_v[out_idx] = f32_to_bf16(-1e30f);
            cand_i[out_idx] = 0;
        }
        return;
    }

    uint v_end     = min(v_start + p.slice_len, p.V);
    uint n_rows    = v_end - v_start;
    uint n_blks    = (n_rows + 7u) >> 3; // <= 25 (EXACT 5 * 5!)
    uint blk_start = v_start >> 3;

    constexpr uint LDW = 68u; // 64 halfs + 4 pad (8B aligned for half4!)
    // Total TG mem: 5.44 KB (tg_W, reused for tg_C!) + 2.80 KB (tg_static) = 8.24 KB -> 3 TGs/core = 15 warps/core!
    threadgroup half tg_W[5][8 * LDW];
    threadgroup half tg_static[7][200];

    const uint sub_g    = lane >> 4;        // 0..1
    const uint row_in_8 = (lane >> 1) & 7u; // 0..7
    const uint sub_w    = lane & 1u;        // 0..1
    const uint wdst_off = row_in_8 * LDW + sub_g * 32u + sub_w * 16u;
    const uint r_out_lane = lane >> 2;
    const uint c_pair     = lane & 3u;
    threadgroup float* tg_C_sg = (threadgroup float*)&tg_W[sg][0];

    for (uint blk = sg; blk < n_blks; blk += 5u) {
        uint g_blk = blk_start + blk;
        device const uint2* wp = (device const uint2*)(W_q4 + size_t(g_blk) * 72u * 8u);
        device const half2* sp = W_sb + size_t(g_blk) * 72u * 8u;

        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint2 w2_cur = wp[lane];
        half2 sb_cur = sp[sub_g * 8u + row_in_8];

        for (uint g2 = 0u; g2 < 36u; ++g2) {
            half sc = sb_cur.x, bi = sb_cur.y;
            uint wx = w2_cur.x, wy = w2_cur.y;
            threadgroup half* wd = &tg_W[sg][wdst_off];
            ushort4 u0 = ushort4(wx & 15u, (wx >> 4) & 15u, (wx >> 8) & 15u, (wx >> 12) & 15u) | ushort4(0x6400u);
            ushort4 u1 = ushort4((wx >> 16) & 15u, (wx >> 20) & 15u, (wx >> 24) & 15u, (wx >> 28) & 15u) | ushort4(0x6400u);
            ushort4 u2 = ushort4(wy & 15u, (wy >> 4) & 15u, (wy >> 8) & 15u, (wy >> 12) & 15u) | ushort4(0x6400u);
            ushort4 u3 = ushort4((wy >> 16) & 15u, (wy >> 20) & 15u, (wy >> 24) & 15u, (wy >> 28) & 15u) | ushort4(0x6400u);
            *(threadgroup half4*)(wd +  0u) = (as_type<half4>(u0) - half4(1024.0h)) * sc + bi;
            *(threadgroup half4*)(wd +  4u) = (as_type<half4>(u1) - half4(1024.0h)) * sc + bi;
            *(threadgroup half4*)(wd +  8u) = (as_type<half4>(u2) - half4(1024.0h)) * sc + bi;
            *(threadgroup half4*)(wd + 12u) = (as_type<half4>(u3) - half4(1024.0h)) * sc + bi;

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

        uint r_out = blk * 8u + r_out_lane;
        if (r_out < n_rows) {
            float fb = fold_b[v_start + r_out];
            uint c0 = c_pair * 2u;
            uint c1 = c0 + 1u;
            if (c0 < FC_M) {
                float val = bf16_to_f32(f32_to_bf16(tg_C_sg[r_out_lane * 8u + c0])) + fb;
                tg_static[c0][r_out] = half(bf16_to_f32(f32_to_bf16(val)));
            }
            if (c1 < FC_M) {
                float val = bf16_to_f32(f32_to_bf16(tg_C_sg[r_out_lane * 8u + c1])) + fb;
                tg_static[c1][r_out] = half(bf16_to_f32(f32_to_bf16(val)));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = sg; pos < FC_M; pos += 5u) {
        for (uint k = 0u; k < 4u; ++k) {
            float bv = -INFINITY;
            int   bi = -1;
            for (uint r = lane; r < n_rows; r += 32u) {
                float val = float(tg_static[pos][r]);
                if (val > bv) { bv = val; bi = int(r); }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int   oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                uint out_idx = pos * 4096u + sl * 4u + k;
                if (bi >= 0) {
                    cand_v[out_idx] = f32_to_bf16(bv);
                    cand_i[out_idx] = int(v_start + uint(bi));
                    tg_static[pos][bi] = half(-65000.0h);
                } else {
                    cand_v[out_idx] = f32_to_bf16(-1e30f);
                    cand_i[out_idx] = 0;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Folded RNN-Markov Head (All count steps run sequentially inside 1 Command Buffer!)
// ----------------------------------------------------------------------------

// Precompute ctx_rnn[i, 768] (FP32) = concat(x[i+1], f_rnn) @ rnn_proj_w[:, 512:5120].T + rnn_proj_b
// Grid: (768 / 4 = 192, 1, 1), TG: 128 (4 sgs = 4 rows/TG)
kernel void dspark_markov_context(
    device const bf8*    X_draft    [[buffer(0)]], // [8, 288] bf8 (read rows 1..count)
    device const bf8*    f_rnn      [[buffer(1)]], // [288] bf8
    device const bf8*    rnn_proj_w [[buffer(2)]], // [768, 640] bf8 (full [768, 5120]; cols 64..639 = 512..5119!)
    device const ushort* rnn_proj_b [[buffer(3)]], // [768] BF16
    device float*        ctx_rnn    [[buffer(4)]], // [7, 768] FP32
    constant uint&       count      [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 4 + sg;
    device const bf8* wp = rnn_proj_w + size_t(row) * 640 + 64; // offset by 512 bf16 = 64 bf8!

    // Constant f_rnn contribution (shared across all i=0..count-1!)
    float f_acc = 0.0f;
    for (uint i = lane; i < 288; i += 32) {
        bf8 w = wp[288 + i];
        bf8 f = f_rnn[i];
        f_acc += dot(float4(w.lo), float4(f.lo)) + dot(float4(w.hi), float4(f.hi));
    }
    f_acc = simd_sum(f_acc);

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0;
    for (uint i = lane; i < 288; i += 32) {
        bf8 w = wp[i];
        float4 wlo = float4(w.lo), whi = float4(w.hi);
        { bf8 x = X_draft[1u * 288 + i]; a0 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (count > 1) { bf8 x = X_draft[2u * 288 + i]; a1 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (count > 2) { bf8 x = X_draft[3u * 288 + i]; a2 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (count > 3) { bf8 x = X_draft[4u * 288 + i]; a3 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (count > 4) { bf8 x = X_draft[5u * 288 + i]; a4 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (count > 5) { bf8 x = X_draft[6u * 288 + i]; a5 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (count > 6) { bf8 x = X_draft[7u * 288 + i]; a6 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
    }
    a0 = simd_sum(a0);
    if (count > 1) a1 = simd_sum(a1);
    if (count > 2) a2 = simd_sum(a2);
    if (count > 3) a3 = simd_sum(a3);
    if (count > 4) a4 = simd_sum(a4);
    if (count > 5) a5 = simd_sum(a5);
    if (count > 6) a6 = simd_sum(a6);
    if (lane == 0) {
        float base_f = f_acc + bf16_to_f32(rnn_proj_b[row]);
        ctx_rnn[0u * 768 + row] = a0 + base_f;
        if (count > 1) ctx_rnn[1u * 768 + row] = a1 + base_f;
        if (count > 2) ctx_rnn[2u * 768 + row] = a2 + base_f;
        if (count > 3) ctx_rnn[3u * 768 + row] = a3 + base_f;
        if (count > 4) ctx_rnn[4u * 768 + row] = a4 + base_f;
        if (count > 5) ctx_rnn[5u * 768 + row] = a5 + base_f;
        if (count > 6) ctx_rnn[6u * 768 + row] = a6 + base_f;
    }
}

// Single-TG GRU recurrence step `step_i` (0..count-1) -> updates state[256] & latent[256] (BF16)!
// Grid: (1, 1, 1), TG: 256 threads (1 thread per rank dim r = 0..255!)
kernel void dspark_markov_gru_step(
    device ushort*       state      [[buffer(0)]], // [256] BF16 (in/out)
    device ushort*       latent_out [[buffer(1)]], // [256] BF16
    device const ushort* markov_w1  [[buffer(2)]], // [V_pad, 256] BF16
    device const bf8*    rnn_proj_w [[buffer(3)]], // [768, 640] bf8 (read cols 0..63 = 0..511!)
    device const float*  ctx_rnn    [[buffer(4)]], // [7, 768] FP32
    device const int*    draft_toks [[buffer(5)]], // [8] int32 (draft_toks[0] = anchor, draft_toks[i] = step i-1!)
    constant uint&       step_i     [[buffer(6)]], // 0..count-1
    uint r [[thread_index_in_threadgroup]]         // 0..255
) {
    threadgroup float tg_in[512];
    int prev_tok = draft_toks[step_i];
    float st_prev = (step_i == 0) ? 0.0f : bf16_to_f32(state[r]);
    tg_in[r]       = st_prev;
    tg_in[256 + r] = bf16_to_f32(markov_w1[size_t(prev_tok) * 256 + r]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bf8* wg = rnn_proj_w + size_t(r) * 640;
    device const bf8* wc = rnn_proj_w + size_t(256 + r) * 640;
    device const bf8* wo = rnn_proj_w + size_t(512 + r) * 640;

    float ag = ctx_rnn[size_t(step_i) * 768 + r];
    float ac = ctx_rnn[size_t(step_i) * 768 + 256 + r];
    float ao = ctx_rnn[size_t(step_i) * 768 + 512 + r];

    for (uint i = 0; i < 64; ++i) {
        float4 xlo = *(threadgroup const float4*)(tg_in + i * 8 + 0);
        float4 xhi = *(threadgroup const float4*)(tg_in + i * 8 + 4);
        bf8 bg = wg[i]; ag += dot(xlo, float4(bg.lo)) + dot(xhi, float4(bg.hi));
        bf8 bc = wc[i]; ac += dot(xlo, float4(bc.lo)) + dot(xhi, float4(bc.hi));
        bf8 bo = wo[i]; ao += dot(xlo, float4(bo.lo)) + dot(xhi, float4(bo.hi));
    }

    // Match dspark.py exact BF16 rounding of raw, gate, candidate, state, latent!
    float rg = bf16_to_f32(f32_to_bf16(ag));
    float rc = bf16_to_f32(f32_to_bf16(ac));
    float ro = bf16_to_f32(f32_to_bf16(ao));

    float g = bf16_to_f32(f32_to_bf16(fast_sigmoid(rg)));
    float c = bf16_to_f32(f32_to_bf16(metal::precise::tanh(rc)));
    float new_st = g * st_prev + (1.0f - g) * c;
    float lat    = metal::precise::tanh(ro);

    state[r]      = f32_to_bf16(new_st);
    latent_out[r] = f32_to_bf16(lat);
}

// R6.10b: 32-lane 512B-coalesced burst per candidate + register-resident latent (ZERO tg_lat, ZERO loop over K!)
// Grid: (128, 1, 1), TG: 128 (4 sgs x 8 candidates/sg = 32 candidates/TG)
kernel void dspark_markov_score_4096(
    device const bf8*    latent    [[buffer(0)]], // [32] bf8 (256 bf16)
    device const bf8*    fold_w    [[buffer(1)]], // [V, 32] bf8 (256 bf16)
    device const ushort* cand_v    [[buffer(2)]], // [count, 4096] BF16
    device const int*    cand_i    [[buffer(3)]], // [count, 4096] int32
    device float*        part_val  [[buffer(4)]], // [128] FP32
    device int*          part_tok  [[buffer(5)]], // [128] int32
    device float*        part_sum  [[buffer(6)]], // [128] FP32
    constant uint&       step_i    [[buffer(7)]],
    constant float&      softcap   [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    bf8 lb = latent[lane];
    float4 llo = float4(lb.lo), lhi = float4(lb.hi);

    size_t step_off = size_t(step_i) * 4096u + size_t(tgid) * 32u + size_t(sg) * 8u;
    threadgroup float tg_lg[4][8];
    threadgroup float sv_arr[4];
    threadgroup int   st_arr[4];

    float my_v = -INFINITY;
    int   my_t = 0x7fffffff;

    int v_cur = cand_i[step_off];
    bf8 wb_cur = fold_w[size_t(v_cur) * 32u + lane];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        int v_nxt = (k + 1u < 8u) ? cand_i[step_off + k + 1u] : v_cur;
        bf8 wb_nxt = (k + 1u < 8u) ? fold_w[size_t(v_nxt) * 32u + lane] : wb_cur;
        float acc = simd_sum(dot(float4(wb_cur.lo), llo) + dot(float4(wb_cur.hi), lhi));
        if (lane == 0u) {
            float sv = bf16_to_f32(cand_v[step_off + k]);
            float z  = sv + bf16_to_f32(f32_to_bf16(acc));
            float lg = bf16_to_f32(f32_to_bf16(softcap * metal::precise::tanh(z / softcap)));
            tg_lg[sg][k] = lg;
            if (lg > my_v || (lg == my_v && v_cur < my_t)) { my_v = lg; my_t = v_cur; }
        }
        v_cur = v_nxt;
        wb_cur = wb_nxt;
    }
    if (lane == 0u) { sv_arr[sg] = my_v; st_arr[sg] = my_t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tg_max = max(max(sv_arr[0], sv_arr[1]), max(sv_arr[2], sv_arr[3]));
    float es = (lane < 8u) ? metal::exp(tg_lg[sg][lane] - tg_max) : 0.0f;
    es = simd_sum(es);
    threadgroup float ss_arr[4];
    if (lane == 0u) ss_arr[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sv_arr[0]; int bt = st_arr[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv_arr[s] > bv || (sv_arr[s] == bv && st_arr[s] < bt)) { bv = sv_arr[s]; bt = st_arr[s]; }
        }
        part_val[tgid] = bv;
        part_tok[tgid] = bt;
        part_sum[tgid] = ss_arr[0] + ss_arr[1] + ss_arr[2] + ss_arr[3];
    }
}

// Reduce 128 TG winners -> write draft_toks[step_i + 1] AND draft_conf[step_i] (softmax max prob)!
// Grid: (1, 1, 1), TG: 128
kernel void dspark_markov_pick_winner(
    device const float* part_val   [[buffer(0)]], // [128]
    device const int*   part_tok   [[buffer(1)]], // [128]
    device const float* part_sum   [[buffer(2)]], // [128]
    device int*         draft_toks [[buffer(3)]], // [8]
    device float*       draft_conf [[buffer(4)]], // [8]
    constant uint&      step_i     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    float lv = part_val[tid];
    int   lt = part_tok[tid];
    float ls = part_sum[tid];
    float bv = lv;
    int   bt = lt;
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int   ot = simd_shuffle_xor(bt, off);
        if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
    }
    threadgroup float sv[4];
    threadgroup int   st[4];
    if (lane == 0) { sv[sg] = bv; st[sg] = bt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = max(max(sv[0], sv[1]), max(sv[2], sv[3]));
    float es = simd_sum(ls * metal::exp(lv - gmax));
    threadgroup float ss[4];
    if (lane == 0) ss[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mv = sv[0]; int mt = st[0];
        for (uint s = 1; s < 4; ++s) {
            if (sv[s] > mv || (sv[s] == mv && st[s] < mt)) { mv = sv[s]; mt = st[s]; }
        }
        float z = ss[0] + ss[1] + ss[2] + ss[3];
        draft_toks[step_i + 1] = mt;
        draft_conf[step_i]     = (z > 0.0f) ? (1.0f / z) : 0.0f;
    }
}

// R6.10: Fused Pick-Winner(step_i) + Next GRU-Step(step_i + 1) -> deletes 6 sequential dual-die barriers! (0-ULP exact!)
// Grid: (1, 1, 1), TG: 256 (threads 0..127 reduce 128 TG winners; then ALL 256 threads run next GRU step!)
kernel void dspark_markov_pick_and_gru(
    device const float*  part_val   [[buffer(0)]], // [128]
    device const int*    part_tok   [[buffer(1)]], // [128]
    device const float*  part_sum   [[buffer(2)]], // [128]
    device int*          draft_toks [[buffer(3)]], // [8]
    device float*        draft_conf [[buffer(4)]], // [8]
    device ushort*       state      [[buffer(5)]], // [256] BF16 (in/out)
    device ushort*       latent_out [[buffer(6)]], // [256] BF16
    device const ushort* markov_w1  [[buffer(7)]], // [V_pad, 256] BF16
    device const bf8*    rnn_proj_w [[buffer(8)]], // [768, 640] bf8
    device const float*  ctx_rnn    [[buffer(9)]], // [7, 768] FP32
    constant uint&       step_i     [[buffer(10)]],// 0..count-1
    constant uint&       do_next    [[buffer(11)]],// 1 if step_i + 1 < count, else 0
    uint tid  [[thread_index_in_threadgroup]],     // 0..255
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sv[4];
    threadgroup int   st[4];
    threadgroup float ss[4];
    threadgroup int   tg_winner;
    threadgroup float tg_in[512];

    float lv = 0.0f, ls = 0.0f;
    int   lt = 0x7fffffff;
    if (tid < 128u) {
        lv = part_val[tid];
        lt = part_tok[tid];
        ls = part_sum[tid];
        float bv = lv;
        int   bt = lt;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int   ot = simd_shuffle_xor(bt, off);
            if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
        }
        if (lane == 0u) { sv[sg] = bv; st[sg] = bt; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float gmax = max(max(sv[0], sv[1]), max(sv[2], sv[3]));
        float es = simd_sum(ls * metal::exp(lv - gmax));
        if (lane == 0u) ss[sg] = es;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float mv = sv[0]; int mt = st[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[s] > mv || (sv[s] == mv && st[s] < mt)) { mv = sv[s]; mt = st[s]; }
        }
        float z = ss[0] + ss[1] + ss[2] + ss[3];
        draft_toks[step_i + 1u] = mt;
        draft_conf[step_i]      = (z > 0.0f) ? (1.0f / z) : 0.0f;
        tg_winner = mt;
    }
    if (do_next == 0u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint next_i  = step_i + 1u;
    int prev_tok = tg_winner;
    uint r = tid; // 0..255
    float st_prev = bf16_to_f32(state[r]);
    tg_in[r]        = st_prev;
    tg_in[256u + r] = bf16_to_f32(markov_w1[size_t(prev_tok) * 256u + r]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bf8* wg = rnn_proj_w + size_t(r) * 640u;
    device const bf8* wc = rnn_proj_w + size_t(256u + r) * 640u;
    device const bf8* wo = rnn_proj_w + size_t(512u + r) * 640u;

    float ag = ctx_rnn[size_t(next_i) * 768u + r];
    float ac = ctx_rnn[size_t(next_i) * 768u + 256u + r];
    float ao = ctx_rnn[size_t(next_i) * 768u + 512u + r];

    for (uint i = 0u; i < 64u; ++i) {
        float4 xlo = *(threadgroup const float4*)(tg_in + i * 8u + 0u);
        float4 xhi = *(threadgroup const float4*)(tg_in + i * 8u + 4u);
        bf8 bg = wg[i]; ag += dot(xlo, float4(bg.lo)) + dot(xhi, float4(bg.hi));
        bf8 bc = wc[i]; ac += dot(xlo, float4(bc.lo)) + dot(xhi, float4(bc.hi));
        bf8 bo = wo[i]; ao += dot(xlo, float4(bo.lo)) + dot(xhi, float4(bo.hi));
    }

    float rg = bf16_to_f32(f32_to_bf16(ag));
    float rc = bf16_to_f32(f32_to_bf16(ac));
    float ro = bf16_to_f32(f32_to_bf16(ao));

    float g = bf16_to_f32(f32_to_bf16(fast_sigmoid(rg)));
    float c = bf16_to_f32(f32_to_bf16(metal::precise::tanh(rc)));
    float new_st = g * st_prev + (1.0f - g) * c;
    float lat    = metal::precise::tanh(ro);

    state[r]      = f32_to_bf16(new_st);
    latent_out[r] = f32_to_bf16(lat);
}
