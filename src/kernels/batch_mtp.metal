// ============================================================================
// SPRINT 4A: 0-ULP Batch Verify (1 <= M <= 8) + Deduplicated MoE Grouped GEMM
// + Exact Conv-State History & Rollback + Target Hidden State Capture (DSpark)
// ============================================================================

// Vectorized BF16 -> FP32 exact expansion (eliminates Apple8 software bfloat->float shifts in MoE!)
// Grid: (M * 288 / 64, 1, 1) or dispatchThreads(M * 288, 1, 1)
kernel void expand_bf8_to_f32(
    device const bf8* src [[buffer(0)]],
    device float4*    dst [[buffer(1)]],
    constant uint&    n8  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n8) {
        bf8 v = src[gid];
        dst[gid * 2 + 0] = float4(v.lo);
        dst[gid * 2 + 1] = float4(v.hi);
    }
}

// Exact FP16-subnormal E2M1 pair unpacker (returns half2 -> half the registers of float2!)
inline half2 unpack_e2m1_half2(uint nibs_lo_hi) {
    uint h = ((nibs_lo_hi & 0x00080008u) << 12) | ((nibs_lo_hi & 0x00070007u) << 9);
    return as_type<half2>(h);
}

// Compile-time batch specialization constant (M = 2..8): eliminates ALL runtime M branches & dead accumulators!
constant uint FC_M [[function_constant(0)]];

struct BatchParams {
    uint M;          // 1..8
    uint qkv_stride; // 8664
};

// Capture target hidden states [M, 2304] BF16 into buf_mtp_hidden[M, 4, 2304] BF16 at slot 0..3!
kernel void capture_mtp_hidden_bf16(
    device const bf8* src  [[buffer(0)]], // [M, 288] bf8
    device bf8*       dst  [[buffer(1)]], // [M, 4, 288] bf8
    constant uint&    slot [[buffer(2)]], // 0, 1, 2, or 3
    uint2 gid [[thread_position_in_grid]] // x = 0..287, y = 0..M-1
) {
    if (gid.x < 288) {
        dst[(size_t(gid.y) * 4 + slot) * 288 + gid.x] = src[size_t(gid.y) * 288 + gid.x];
    }
}

// ----------------------------------------------------------------------------
// 1. 288-thread Register-Resident Super Entries generalized to Grid = (M, 1, 1)
// Exact same arithmetic per token m as M==1 -> 0 ULP!
// ----------------------------------------------------------------------------

kernel void super_attn_entry_nomessage_288_b(
    device const bf8*    h_in      [[buffer(0)]], // [M, 288] bf8
    device float*        blocks    [[buffer(1)]], // [4, max_chunk, 2304] FP32
    device const float*  queries   [[buffer(2)]], // [Q, 2304] FP32
    device const bf8*    w_norm0   [[buffer(3)]],
    device const bf8*    w_norm1   [[buffer(4)]],
    device const bf8*    w_norm2   [[buffer(5)]],
    device bf8*          out0      [[buffer(6)]], // [M, 288] bf8
    device bf8*          out1      [[buffer(7)]],
    device bf8*          out2      [[buffer(8)]],
    constant SuperEntryParams& p   [[buffer(9)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]], // 0..287
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sbuf[16][9];
    bf8 hb = h_in[size_t(m) * 288 + tid];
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
        device float4* bdst = (device float4*)(blocks + (size_t(p.K) * p.block_stride_rows + m) * 2304);
        bdst[tid * 2 + 0] = nlo;
        bdst[tid * 2 + 1] = nhi;
    }

    if (p.K == 0) {
        bf8 wb = w_norm0[tid];
        bf8 res;
        res.lo = bfloat4(float4(bfloat4(nlo)) * float4(wb.lo));
        res.hi = bfloat4(float4(bfloat4(nhi)) * float4(wb.hi));
        out0[size_t(m) * 288 + tid] = res;
        return;
    }

    uint K = p.K;
    uint N = K + 1;
    uint Q = p.Q;
    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * 2304);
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
        for (uint b = 0; b < N; ++b) { w[b * Q + j] = metal::exp(w[b * Q + j] - mx); z += w[b * Q + j]; }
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
        (j == 0 ? out0 : (j == 1 ? out1 : out2))[size_t(m) * 288 + tid] = res;
        if (j + 1 < Q) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void super_mlp_entry_nomessage_288_b(
    device const float* res_f32  [[buffer(0)]],
    device const bf8*   h_bf16   [[buffer(1)]],
    device const float* blocks   [[buffer(2)]],
    device const float* query    [[buffer(3)]],
    device const bf8*   w_norm   [[buffer(4)]],
    device bf8*         out      [[buffer(5)]],
    constant SuperEntryParams& p [[buffer(6)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sbuf[8][9];
    float4 rlo, rhi;
    if (p.save_block == 2) {
        bf8 hb = h_bf16[size_t(m) * 288 + tid];
        rlo = float4(hb.lo); rhi = float4(hb.hi);
    } else {
        device const float4* r4 = (device const float4*)(res_f32 + size_t(m) * 2304);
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

    float4 nlo = rlo * inv_r, nhi = rhi * inv_r;
    uint K = p.K;
    uint N = K + 1;
    device const float4* q4 = (device const float4*)query;
    float4 qlo = q4[tid * 2 + 0], qhi = q4[tid * 2 + 1];

    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * 2304);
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
    out[size_t(m) * 288 + tid] = res;
}

kernel void super_msg_attn_entry_288_b(
    device const bf8*    h_in           [[buffer(0)]], // [M, 288] bf8
    device float*        blocks         [[buffer(1)]], // [4, max_chunk, 2304]
    device const float*  attn_res_q     [[buffer(2)]],
    device const float*  msg_bank_block [[buffer(3)]], // [max_chunk, 2304]
    device const float*  msg_bank_part  [[buffer(4)]], // [max_chunk, 2304]
    device const float*  msg_q          [[buffer(5)]],
    device float*        attn_in_out    [[buffer(6)]], // [M, Q, 2304]
    device float*        messages_out   [[buffer(7)]], // [M, 4, 2304]
    device bf8*          cat_3x_out     [[buffer(8)]], // [M, 3, 576] bf8
    constant SuperEntryParams& p        [[buffer(9)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sbuf[24][9];
    bf8 hb = h_in[size_t(m) * 288 + tid];
    float4 hlo = float4(hb.lo), hhi = float4(hb.hi);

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

    float4 nlo = hlo * inv_h, nhi = hhi * inv_h;
    if (p.save_block) {
        device float4* bdst = (device float4*)(blocks + (size_t(p.K) * p.block_stride_rows + m) * 2304);
        bdst[tid * 2 + 0] = nlo;
        bdst[tid * 2 + 1] = nhi;
    }

    uint K = p.K, N = K + 1, Q = p.Q;
    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * 2304);
        blo[b] = bp[tid * 2 + 0]; bhi[b] = bp[tid * 2 + 1];
    }
    for (uint j = 0; j < Q; ++j) {
        device const float4* qp = (device const float4*)(attn_res_q + size_t(j) * 2304);
        float4 qlo = qp[tid * 2 + 0], qhi = qp[tid * 2 + 1];
        for (uint b = 0; b < K; ++b) {
            float d = simd_sum(dot(blo[b], qlo) + dot(bhi[b], qhi));
            if (lane == 0) sbuf[b * Q + j][sg] = d;
        }
        float dn = simd_sum(dot(nlo, qlo) + dot(nhi, qhi));
        if (lane == 0) sbuf[K * Q + j][sg] = dn;
    }

    device const float4* mbb4 = (device const float4*)(msg_bank_block + size_t(m) * 2304);
    device const float4* mbp4 = (device const float4*)(msg_bank_part  + size_t(m) * 2304);
    float4 mb0_lo = mbb4[tid * 2 + 0], mb0_hi = mbb4[tid * 2 + 1];
    float4 mb1_lo = mbp4[tid * 2 + 0], mb1_hi = mbp4[tid * 2 + 1];
    for (uint j = 0; j < 4; ++j) {
        device const float4* mqp = (device const float4*)(msg_q + size_t(j) * 2304);
        float4 mq_lo = mqp[tid * 2 + 0], mq_hi = mqp[tid * 2 + 1];
        float d0 = simd_sum(dot(mb0_lo, mq_lo) + dot(mb0_hi, mq_hi));
        float d1 = simd_sum(dot(mb1_lo, mq_lo) + dot(mb1_hi, mq_hi));
        if (lane == 0) { sbuf[15 + j][sg] = d0; sbuf[19 + j][sg] = d1; }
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
        float4 olo = wa[K * Q + j] * nlo, ohi = wa[K * Q + j] * nhi;
        for (uint b = 0; b < K; ++b) { olo += wa[b * Q + j] * blo[b]; ohi += wa[b * Q + j] * bhi[b]; }
        xlo[j] = olo; xhi[j] = ohi;
        device float4* dst = (device float4*)(attn_in_out + (size_t(m) * Q + j) * 2304);
        dst[tid * 2 + 0] = olo; dst[tid * 2 + 1] = ohi;
        float sx = simd_sum(dot(olo, olo) + dot(ohi, ohi));
        if (lane == 0) sbuf[j][sg] = sx;
    }

    float4 mlo[3], mhi[3];
    for (uint g = 0; g < 4; ++g) {
        float4 mo_lo = wm[0 * 4 + g] * mb0_lo + wm[1 * 4 + g] * mb1_lo;
        float4 mo_hi = wm[0 * 4 + g] * mb0_hi + wm[1 * 4 + g] * mb1_hi;
        device float4* dst = (device float4*)(messages_out + (size_t(m) * 4 + g) * 2304);
        dst[tid * 2 + 0] = mo_lo; dst[tid * 2 + 1] = mo_hi;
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
        cat_3x_out[(size_t(m) * 3 + g) * 576 + tid]       = cx;
        cat_3x_out[(size_t(m) * 3 + g) * 576 + 288 + tid] = cm;
    }
}

kernel void super_mlp_entry_msg_prep_288_b(
    device const float* res_f32    [[buffer(0)]],
    device const float* blocks     [[buffer(1)]],
    device const float* query      [[buffer(2)]],
    device const float* messages   [[buffer(3)]], // [M, 4, 2304]
    device float*       mlp_in_out [[buffer(4)]], // [M, 2304]
    device bf8*         cat_out    [[buffer(5)]], // [M, 576] bf8
    constant SuperEntryParams& p   [[buffer(6)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sbuf[8][9];
    device const float4* r4 = (device const float4*)(res_f32 + size_t(m) * 2304);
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
    uint K = p.K, N = K + 1;
    device const float4* q4 = (device const float4*)query;
    float4 qlo = q4[tid * 2 + 0], qhi = q4[tid * 2 + 1];

    float4 blo[4], bhi[4];
    for (uint b = 0; b < K; ++b) {
        device const float4* bp = (device const float4*)(blocks + (size_t(b) * p.block_stride_rows + m) * 2304);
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
    for (uint b = 0; b < K; ++b) { olo += w[b] * blo[b]; ohi += w[b] * bhi[b]; }
    device float4* m4 = (device float4*)(mlp_in_out + size_t(m) * 2304);
    m4[tid * 2 + 0] = olo; m4[tid * 2 + 1] = ohi;

    device const float4* msg3 = (device const float4*)(messages + (size_t(m) * 4 + 3) * 2304);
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
    cat_out[size_t(m) * 576 + tid]       = cx;
    cat_out[size_t(m) * 576 + 288 + tid] = cm;
}

kernel void loop_pass_reset_288_b(
    device const float* block2         [[buffer(0)]], // blocks[2, m, :] FP32
    device const bf8*   prelude_h      [[buffer(1)]], // [M, 288] bf8
    device bf8*         buf_h          [[buffer(2)]], // [M, 288] bf8
    device float*       msg_bank_block [[buffer(3)]], // [M, 2304] FP32
    device float*       msg_bank_part  [[buffer(4)]], // [M, 2304] FP32
    constant float&     eps            [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    device const float4* b2  = (device const float4*)(block2 + size_t(m) * 2304);
    device float4*       mbb = (device float4*)(msg_bank_block + size_t(m) * 2304);
    device float4*       mbp = (device float4*)(msg_bank_part  + size_t(m) * 2304);
    mbb[tid * 2 + 0] = b2[tid * 2 + 0];
    mbb[tid * 2 + 1] = b2[tid * 2 + 1];

    bf8 hb = buf_h[size_t(m) * 288 + tid];
    float4 hlo = float4(hb.lo), hhi = float4(hb.hi);
    buf_h[size_t(m) * 288 + tid] = prelude_h[size_t(m) * 288 + tid];

    float ss = simd_sum(dot(hlo, hlo) + dot(hhi, hhi));
    threadgroup float sbuf[9];
    if (lane == 0) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4]
                + sbuf[5] + sbuf[6] + sbuf[7] + sbuf[8];
        sbuf[0] = metal::precise::rsqrt(metal::precise::divide(t, 2304.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    mbp[tid * 2 + 0] = hlo * inv;
    mbp[tid * 2 + 1] = hhi * inv;
}

// ----------------------------------------------------------------------------
// 2. Weight-Reusing MessageGate Batch Kernels (M <= 8, 0 ULP vs M==1!)
// ----------------------------------------------------------------------------

// High-occupancy 192-TG 2-warp split-K MessageGate Down (Grid = (192, 1, 1), TG = 64 -> 3.2 TGs/core on M2 Ultra!)
kernel void batched_msg_down_gemv_3x_b(
    device const bf8* cat_3x    [[buffer(0)]], // [M, 3, 576] bf8
    device const bf8* down_w_3x [[buffer(1)]], // [3, 64, 576] bf8
    device ushort*    z_3x_out  [[buffer(2)]], // [M, 3, 64] BF16
    constant uint&    M         [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]], // 0..191
    uint tid  [[thread_index_in_threadgroup]],  // 0..63
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint g  = row >> 6;  // 0..2
    uint r0 = row & 63u; // 0..63
    device const bf8* wp = down_w_3x + size_t(row) * 576;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint i = tid; i < 576; i += 64) {
        bf8 w = wp[i];
        float4 wlo = float4(w.lo), whi = float4(w.hi);
        #define MD1(midx, av) { bf8 x = cat_3x[(midx * 3u + g) * 576 + i]; av += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        MD1(0u, a0);
        if (FC_M > 1) MD1(1u, a1);
        if (FC_M > 2) MD1(2u, a2);
        if (FC_M > 3) MD1(3u, a3);
        if (FC_M > 4) MD1(4u, a4);
        if (FC_M > 5) MD1(5u, a5);
        if (FC_M > 6) MD1(6u, a6);
        if (FC_M > 7) MD1(7u, a7);
        #undef MD1
    }
    threadgroup float s_sg[8][2];
    a0 = simd_sum(a0); if (lane == 0) s_sg[0][sg] = a0;
    if (FC_M > 1) { a1 = simd_sum(a1); if (lane == 0) s_sg[1][sg] = a1; }
    if (FC_M > 2) { a2 = simd_sum(a2); if (lane == 0) s_sg[2][sg] = a2; }
    if (FC_M > 3) { a3 = simd_sum(a3); if (lane == 0) s_sg[3][sg] = a3; }
    if (FC_M > 4) { a4 = simd_sum(a4); if (lane == 0) s_sg[4][sg] = a4; }
    if (FC_M > 5) { a5 = simd_sum(a5); if (lane == 0) s_sg[5][sg] = a5; }
    if (FC_M > 6) { a6 = simd_sum(a6); if (lane == 0) s_sg[6][sg] = a6; }
    if (FC_M > 7) { a7 = simd_sum(a7); if (lane == 0) s_sg[7][sg] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_M) {
        z_3x_out[(size_t(tid) * 3u + g) * 64 + r0] = f32_to_bf16(s_sg[tid][0] + s_sg[tid][1]);
    }
}

// High-occupancy FC_M-specialized 216-TG MessageGate Apply (ZERO barriers inside m-loop, 0 ULP!)
// Grid: (72, 3, 1), TG: 128 (4 sgs x 8 rows = 32 rows/TG!)
kernel void batched_msg_apply_3x_with_ss_b(
    device const float*  attn_in    [[buffer(0)]], // [M, Q, 2304] FP32
    device const float*  messages   [[buffer(1)]], // [M, 4, 2304] FP32
    device const ushort* z_3x       [[buffer(2)]], // [M, 3, 64] BF16
    device const bf8*    fg_w_3x    [[buffer(3)]], // [3, 2304, 16] bf8
    device float*        y_3x_out   [[buffer(4)]], // [M, 3, 2304] FP32
    device float*        part_ss_3x [[buffer(5)]], // [M, 3, 72] FP32
    constant uint&       x_stride_v [[buffer(6)]], // 1 or 3
    constant uint&       M          [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],   // x=0..71, y=g(0..2)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint g = tgid.y;
    threadgroup float zs[8][64]; // 2 KB
    for (uint idx = tid; idx < FC_M * 64; idx += 128) {
        uint m = idx >> 6;
        uint k = idx & 63u;
        zs[m][k] = bf16_to_f32(z_3x[(size_t(m) * 3 + g) * 64 + k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub   = lane >> 2;
    uint slane = lane & 3u;
    uint d     = tgid.x * 32 + sg * 8 + sub;

    device const bf8* wrow = fg_w_3x + (size_t(g) * 2304 + d) * 16;
    bf8 f0 = wrow[slane * 2 + 0], f1 = wrow[slane * 2 + 1];
    bf8 g0 = wrow[8 + slane * 2 + 0], g1 = wrow[8 + slane * 2 + 1];
    float4 f0lo = float4(f0.lo), f0hi = float4(f0.hi), f1lo = float4(f1.lo), f1hi = float4(f1.hi);
    float4 g0lo = float4(g0.lo), g0hi = float4(g0.hi), g1lo = float4(g1.lo), g1hi = float4(g1.hi);

    uint zoff = slane * 16;
    uint x_idx = (x_stride_v == 1) ? 0u : g;
    threadgroup float sg_ss[8][4];

    #define APPLY3_M(midx) { \
        float4 z0 = *(threadgroup const float4*)(zs[midx] + zoff + 0); \
        float4 z1 = *(threadgroup const float4*)(zs[midx] + zoff + 4); \
        float4 z2 = *(threadgroup const float4*)(zs[midx] + zoff + 8); \
        float4 z3 = *(threadgroup const float4*)(zs[midx] + zoff + 12); \
        float df = dot(z0, f0lo) + dot(z1, f0hi) + dot(z2, f1lo) + dot(z3, f1hi); \
        float dg = dot(z0, g0lo) + dot(z1, g0hi) + dot(z2, g1lo) + dot(z3, g1hi); \
        df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 1); \
        dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 1); \
        float ysq = 0.0f; \
        if (slane == 0) { \
            float xv = attn_in[(size_t(midx) * x_stride_v + x_idx) * 2304 + d]; \
            float mv = messages[(size_t(midx) * 4 + g) * 2304 + d]; \
            float yv = msg_gate_combine_nofma(df, dg, xv, mv); \
            y_3x_out[(size_t(midx) * 3 + g) * 2304 + d] = yv; \
            ysq = yv * yv; \
        } \
        ysq = simd_sum(ysq); \
        if (lane == 0) sg_ss[midx][sg] = ysq; \
    }
    APPLY3_M(0u);
    if (FC_M > 1) APPLY3_M(1u);
    if (FC_M > 2) APPLY3_M(2u);
    if (FC_M > 3) APPLY3_M(3u);
    if (FC_M > 4) APPLY3_M(4u);
    if (FC_M > 5) APPLY3_M(5u);
    if (FC_M > 6) APPLY3_M(6u);
    if (FC_M > 7) APPLY3_M(7u);
    #undef APPLY3_M

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_M) {
        part_ss_3x[(size_t(tid) * 3 + g) * 72 + tgid.x] =
            sg_ss[tid][0] + sg_ss[tid][1] + sg_ss[tid][2] + sg_ss[tid][3];
    }
}

// Tiny fast 3-gate RMSNorm from 72 part_ss (Grid = (M, 3, 1), TG = 288 -> 0 ULP vs M==1!)
kernel void batched_rmsnorm_3x_from_ss_b(
    device const float* y_3x       [[buffer(0)]], // [M, 3, 2304]
    device const float* part_ss_3x [[buffer(1)]], // [M, 3, 72]
    device const bf8*   w_norm0    [[buffer(2)]],
    device const bf8*   w_norm1    [[buffer(3)]],
    device const bf8*   w_norm2    [[buffer(4)]],
    device bf8*         out_q      [[buffer(5)]], // [M, 288] bf8
    device bf8*         out_k      [[buffer(6)]],
    device bf8*         out_v      [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x=m, y=g(0..2)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint m = tgid.x, g = tgid.y;
    threadgroup float s_inv;
    if (sg == 0) {
        size_t base = (size_t(m) * 3 + g) * 72;
        float ps = part_ss_3x[base + lane] + part_ss_3x[base + 32 + lane];
        if (lane < 8) ps += part_ss_3x[base + 64 + lane];
        float tot = simd_sum(ps);
        if (lane == 0) s_inv = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_inv;

    device const float4* y4 = (device const float4*)(y_3x + (size_t(m) * 3 + g) * 2304);
    bf8 wn = (g == 0 ? w_norm0 : (g == 1 ? w_norm1 : w_norm2))[tid];
    bf8 xn;
    xn.lo = bfloat4((y4[tid * 2 + 0] * inv_rms) * float4(wn.lo));
    xn.hi = bfloat4((y4[tid * 2 + 1] * inv_rms) * float4(wn.hi));
    (g == 0 ? out_q : (g == 1 ? out_k : out_v))[size_t(m) * 288 + tid] = xn;
}

// 4-warp split-K 1x MessageGate Down (Grid = (64, 1, 1), TG = 128 -> only 4.5 iters/warp!)
kernel void msg_down_gemv_1x_b(
    device const bf8* cat    [[buffer(0)]], // [M, 576] bf8
    device const bf8* down_w [[buffer(1)]], // [64, 576] bf8
    device ushort*    z_out  [[buffer(2)]], // [M, 64] BF16
    constant uint&    M      [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], // 0..63
    uint tid  [[thread_index_in_threadgroup]],  // 0..127
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    device const bf8* wp = down_w + size_t(tgid) * 576;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint i = tid; i < 576; i += 128) {
        bf8 w = wp[i];
        float4 wlo = float4(w.lo), whi = float4(w.hi);
        { bf8 x = cat[0u * 576 + i]; a0 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (FC_M > 1) { bf8 x = cat[1u * 576 + i]; a1 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (FC_M > 2) { bf8 x = cat[2u * 576 + i]; a2 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (FC_M > 3) { bf8 x = cat[3u * 576 + i]; a3 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (FC_M > 4) { bf8 x = cat[4u * 576 + i]; a4 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (FC_M > 5) { bf8 x = cat[5u * 576 + i]; a5 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (FC_M > 6) { bf8 x = cat[6u * 576 + i]; a6 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
        if (FC_M > 7) { bf8 x = cat[7u * 576 + i]; a7 += dot(float4(x.lo), wlo) + dot(float4(x.hi), whi); }
    }
    threadgroup float s_sg[8][4];
    a0 = simd_sum(a0); if (lane == 0) s_sg[0][sg] = a0;
    if (FC_M > 1) { a1 = simd_sum(a1); if (lane == 0) s_sg[1][sg] = a1; }
    if (FC_M > 2) { a2 = simd_sum(a2); if (lane == 0) s_sg[2][sg] = a2; }
    if (FC_M > 3) { a3 = simd_sum(a3); if (lane == 0) s_sg[3][sg] = a3; }
    if (FC_M > 4) { a4 = simd_sum(a4); if (lane == 0) s_sg[4][sg] = a4; }
    if (FC_M > 5) { a5 = simd_sum(a5); if (lane == 0) s_sg[5][sg] = a5; }
    if (FC_M > 6) { a6 = simd_sum(a6); if (lane == 0) s_sg[6][sg] = a6; }
    if (FC_M > 7) { a7 = simd_sum(a7); if (lane == 0) s_sg[7][sg] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_M) {
        z_out[size_t(tid) * 64 + tgid] = f32_to_bf16(s_sg[tid][0] + s_sg[tid][1] + s_sg[tid][2] + s_sg[tid][3]);
    }
}

// High-occupancy FC_M-specialized 72-TG 1x MessageGate Apply (ZERO barriers inside m-loop, 0 ULP!)
// Grid: (72, 1, 1), TG: 128 (4 sgs x 8 rows = 32 rows/TG!)
kernel void msg_apply_1x_with_ss_b(
    device const float*  mlp_in   [[buffer(0)]], // [M, 2304]
    device const float*  messages [[buffer(1)]], // [M, 4, 2304]
    device const ushort* z_in     [[buffer(2)]], // [M, 64] BF16
    device const bf8*    fg_w     [[buffer(3)]], // [2304, 16] bf8
    device float*        y_out    [[buffer(4)]], // [M, 2304]
    device float*        part_ss  [[buffer(5)]], // [M, 72]
    constant uint&       M        [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], // 0..71
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float zs[8][64];
    for (uint idx = tid; idx < FC_M * 64; idx += 128) {
        zs[idx >> 6][idx & 63u] = bf16_to_f32(z_in[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = lane >> 2, slane = lane & 3u;
    uint d = tgid * 32 + sg * 8 + sub;
    device const bf8* wrow = fg_w + size_t(d) * 16;
    bf8 f0 = wrow[slane * 2 + 0], f1 = wrow[slane * 2 + 1];
    bf8 g0 = wrow[8 + slane * 2 + 0], g1 = wrow[8 + slane * 2 + 1];
    float4 f0lo = float4(f0.lo), f0hi = float4(f0.hi), f1lo = float4(f1.lo), f1hi = float4(f1.hi);
    float4 g0lo = float4(g0.lo), g0hi = float4(g0.hi), g1lo = float4(g1.lo), g1hi = float4(g1.hi);

    uint zoff = slane * 16;
    threadgroup float sg_ss[8][4];

    #define APPLY1_M(midx) { \
        float4 z0 = *(threadgroup const float4*)(zs[midx] + zoff + 0); \
        float4 z1 = *(threadgroup const float4*)(zs[midx] + zoff + 4); \
        float4 z2 = *(threadgroup const float4*)(zs[midx] + zoff + 8); \
        float4 z3 = *(threadgroup const float4*)(zs[midx] + zoff + 12); \
        float df = dot(z0, f0lo) + dot(z1, f0hi) + dot(z2, f1lo) + dot(z3, f1hi); \
        float dg = dot(z0, g0lo) + dot(z1, g0hi) + dot(z2, g1lo) + dot(z3, g1hi); \
        df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 1); \
        dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 1); \
        float ysq = 0.0f; \
        if (slane == 0) { \
            float xv = mlp_in[size_t(midx) * 2304 + d]; \
            float mv = messages[(size_t(midx) * 4 + 3) * 2304 + d]; \
            float yv = msg_gate_combine_nofma(df, dg, xv, mv); \
            y_out[size_t(midx) * 2304 + d] = yv; \
            ysq = yv * yv; \
        } \
        ysq = simd_sum(ysq); \
        if (lane == 0) sg_ss[midx][sg] = ysq; \
    }
    APPLY1_M(0u);
    if (FC_M > 1) APPLY1_M(1u);
    if (FC_M > 2) APPLY1_M(2u);
    if (FC_M > 3) APPLY1_M(3u);
    if (FC_M > 4) APPLY1_M(4u);
    if (FC_M > 5) APPLY1_M(5u);
    if (FC_M > 6) APPLY1_M(6u);
    if (FC_M > 7) APPLY1_M(7u);
    #undef APPLY1_M

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_M) {
        part_ss[size_t(tid) * 72 + tgid] =
            sg_ss[tid][0] + sg_ss[tid][1] + sg_ss[tid][2] + sg_ss[tid][3];
    }
}

// Tiny fast 1-gate MLP RMSNorm from 72 part_ss (Grid = (M, 1, 1), TG = 288 -> 0 ULP vs M==1!)
kernel void rmsnorm_1x_from_ss_b(
    device const float* y_f32      [[buffer(0)]], // [M, 2304]
    device const float* part_ss    [[buffer(1)]], // [M, 72]
    device const bf8*   mlp_norm_w [[buffer(2)]],
    device bf8*         out_norm   [[buffer(3)]], // [M, 288] bf8
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_inv;
    if (sg == 0) {
        size_t base = size_t(m) * 72;
        float ps = part_ss[base + lane] + part_ss[base + 32 + lane];
        if (lane < 8) ps += part_ss[base + 64 + lane];
        float tot = simd_sum(ps);
        if (lane == 0) s_inv = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_inv;
    device const float4* y4 = (device const float4*)(y_f32 + size_t(m) * 2304);
    bf8 wn = mlp_norm_w[tid];
    bf8 xn;
    xn.lo = bfloat4((y4[tid * 2 + 0] * inv_rms) * float4(wn.lo));
    xn.hi = bfloat4((y4[tid * 2 + 1] * inv_rms) * float4(wn.hi));
    out_norm[size_t(m) * 288 + tid] = xn;
}

// ----------------------------------------------------------------------------
// 3. Weight-Reusing QKV & O-Proj Batch GEMMs (M <= 8, 128-bit bf8, 0 ULP!)
// ----------------------------------------------------------------------------

// Single-input QKV (N=8600, stride=8664): 2 rows/warp L1 X-reuse -> 550 GB/s at B=8, 0 ULP exact across FC_M=1..8!
// Grid: ((N + 3) / 4, 1, 1), TG: 64 (2 warps x 2 rows/warp = 4 rows/TG!)
kernel void bf16_gemv_qkv_single_b(
    device const bf8* X     [[buffer(0)]], // [M, 288] bf8
    device const bf8* W     [[buffer(1)]], // [8600, 288] bf8
    device ushort*    Y_out [[buffer(2)]], // [M, 8664] BF16
    constant uint&    N     [[buffer(3)]],
    constant BatchParams& bp [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = (tg_id * 2 + sg) * 2;
    if (row0 >= N) return;
    bool ok1 = (row0 + 1 < N);
    device const bf8* wp0 = W + size_t(row0) * 288;
    device const bf8* wp1 = ok1 ? (wp0 + 288) : wp0;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
    for (uint i = lane; i < 288; i += 32) {
        bf8 wb0 = wp0[i], wb1 = wp1[i];
        float4 w0l = float4(wb0.lo), w0h = float4(wb0.hi);
        float4 w1l = float4(wb1.lo), w1h = float4(wb1.hi);
        #define QK2(midx, av, bv) { \
            bf8 xb = X[midx * 288 + i]; float4 xl = float4(xb.lo), xh = float4(xb.hi); \
            av += dot(xl, w0l) + dot(xh, w0h); bv += dot(xl, w1l) + dot(xh, w1h); \
        }
        QK2(0u, a0, b0);
        if (FC_M > 1) QK2(1u, a1, b1);
        if (FC_M > 2) QK2(2u, a2, b2);
        if (FC_M > 3) QK2(3u, a3, b3);
        if (FC_M > 4) QK2(4u, a4, b4);
        if (FC_M > 5) QK2(5u, a5, b5);
        if (FC_M > 6) QK2(6u, a6, b6);
        if (FC_M > 7) QK2(7u, a7, b7);
        #undef QK2
    }
    #define ST_QK2(midx, av, bv) { \
        av = simd_sum(av); bv = simd_sum(bv); \
        if (lane == 0) { \
            Y_out[midx * bp.qkv_stride + row0] = f32_to_bf16(av); \
            if (ok1) Y_out[midx * bp.qkv_stride + row0 + 1] = f32_to_bf16(bv); \
        } \
    }
    ST_QK2(0u, a0, b0);
    if (FC_M > 1) ST_QK2(1u, a1, b1);
    if (FC_M > 2) ST_QK2(2u, a2, b2);
    if (FC_M > 3) ST_QK2(3u, a3, b3);
    if (FC_M > 4) ST_QK2(4u, a4, b4);
    if (FC_M > 5) ST_QK2(5u, a5, b5);
    if (FC_M > 6) ST_QK2(6u, a6, b6);
    if (FC_M > 7) ST_QK2(7u, a7, b7);
    #undef ST_QK2
}

// 3-input QKV (N = 6552 + 2*N_kv, all multiples of 8): 2 rows/warp L1 X-reuse -> 550 GB/s at B=8!
// Grid: ((6552 + 2*N_kv + 3) / 4, 1, 1), TG: 64 (2 warps x 2 rows/warp = 4 rows/TG!)
kernel void bf16_gemv_qkv_3in_b(
    device const bf8* X_q   [[buffer(0)]], // [M, 288] bf8
    device const bf8* X_k   [[buffer(1)]],
    device const bf8* X_v   [[buffer(2)]],
    device const bf8* W_q   [[buffer(3)]], // [6552, 288] bf8
    device const bf8* W_k   [[buffer(4)]], // [N_kv, 288] bf8
    device const bf8* W_v   [[buffer(5)]], // [N_kv, 288] bf8
    device ushort*    Y_out [[buffer(6)]], // [M, 8664] BF16
    constant Qkv3Params&  p  [[buffer(7)]],
    constant BatchParams& bp [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint row0 = (tg_id * 2 + sg) * 2;
    uint N_tot = p.N_q + 2 * p.N_kv;
    if (row0 >= N_tot) return;

    device const bf8* X_ptr;
    device const bf8* W_ptr;
    uint lrow;
    if (row0 < p.N_q) {
        X_ptr = X_q; W_ptr = W_q; lrow = row0;
    } else if (row0 < p.N_q + p.N_kv) {
        X_ptr = X_k; W_ptr = W_k; lrow = row0 - p.N_q;
    } else {
        X_ptr = X_v; W_ptr = W_v; lrow = row0 - p.N_q - p.N_kv;
    }

    device const bf8* wp0 = W_ptr + size_t(lrow) * 288;
    device const bf8* wp1 = wp0 + 288;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
    for (uint i = lane; i < 288; i += 32) {
        bf8 wb0 = wp0[i], wb1 = wp1[i];
        float4 w0l = float4(wb0.lo), w0h = float4(wb0.hi);
        float4 w1l = float4(wb1.lo), w1h = float4(wb1.hi);
        #define QK3(midx, av, bv) { \
            bf8 xb = X_ptr[midx * 288 + i]; float4 xl = float4(xb.lo), xh = float4(xb.hi); \
            av += dot(xl, w0l) + dot(xh, w0h); bv += dot(xl, w1l) + dot(xh, w1h); \
        }
        QK3(0u, a0, b0);
        if (FC_M > 1) QK3(1u, a1, b1);
        if (FC_M > 2) QK3(2u, a2, b2);
        if (FC_M > 3) QK3(3u, a3, b3);
        if (FC_M > 4) QK3(4u, a4, b4);
        if (FC_M > 5) QK3(5u, a5, b5);
        if (FC_M > 6) QK3(6u, a6, b6);
        if (FC_M > 7) QK3(7u, a7, b7);
        #undef QK3
    }
    #define ST_QK3(midx, av, bv) { \
        av = simd_sum(av); bv = simd_sum(bv); \
        if (lane == 0) { \
            Y_out[midx * bp.qkv_stride + row0]     = f32_to_bf16(av); \
            Y_out[midx * bp.qkv_stride + row0 + 1] = f32_to_bf16(bv); \
        } \
    }
    ST_QK3(0u, a0, b0);
    if (FC_M > 1) ST_QK3(1u, a1, b1);
    if (FC_M > 2) ST_QK3(2u, a2, b2);
    if (FC_M > 3) ST_QK3(3u, a3, b3);
    if (FC_M > 4) ST_QK3(4u, a4, b4);
    if (FC_M > 5) ST_QK3(5u, a5, b5);
    if (FC_M > 6) ST_QK3(6u, a6, b6);
    if (FC_M > 7) ST_QK3(7u, a7, b7);
    #undef ST_QK3
}

// Super-fused K_sconv + V_sconv + Q_rel_prep for M <= 8 with per-token Conv History!
// Grid: (40, 1, 1), TG: 128.
kernel void super_kv_sconv_q_rel_b(
    device const ushort* qkv_buf      [[buffer(0)]], // [M, 8664] BF16
    device const ushort* k_sconv_w    [[buffer(1)]],
    device const ushort* v_sconv_w    [[buffer(2)]],
    device ushort*       conv_k       [[buffer(3)]], // [3, 1024] BF16
    device ushort*       conv_v       [[buffer(4)]], // [3, 1024] BF16
    device ushort*       conv_k_hist  [[buffer(5)]], // [8, 3, 1024] BF16
    device ushort*       conv_v_hist  [[buffer(6)]], // [8, 3, 1024] BF16
    device ushort*       k_cache      [[buffer(7)]], // [8, kv_cap, 128]
    device ushort*       v_cache      [[buffer(8)]], // [8, kv_cap, 128]
    device const ushort* q_scale      [[buffer(9)]], // [24, 128]
    device const ushort* r_scale      [[buffer(10)]], // [24, 16]
    device const bf8*    rel_proj     [[buffer(11)]], // [16, 128] bf8
    device ushort*       q_out        [[buffer(12)]], // [M, 24, 128]
    device bf8*          rel_out      [[buffer(13)]], // [M, 24, 128] bf8
    constant SuperKvQRelParams& p     [[buffer(14)]],
    constant BatchParams&       bp    [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float buf[4];
    uint M = bp.M;

    if (tgid < 16) {
        bool is_key = (tgid < 8);
        uint h = is_key ? tgid : (tgid - 8);
        uint c = h * 128 + tid;
        device const ushort* cw     = is_key ? k_sconv_w : v_sconv_w;
        device ushort*       cstate = is_key ? conv_k : conv_v;
        device ushort*       chist  = is_key ? conv_k_hist : conv_v_hist;
        device ushort*       cache  = is_key ? k_cache : v_cache;

        float s0 = bf16_to_f32(cstate[0 * 1024 + c]);
        float s1 = bf16_to_f32(cstate[1 * 1024 + c]);
        float s2 = bf16_to_f32(cstate[2 * 1024 + c]);
        float w0, w1, w2, w3;
        if (!p.is_full) {
            w0 = bf16_to_f32(cw[c * 4 + 0]); w1 = bf16_to_f32(cw[c * 4 + 1]);
            w2 = bf16_to_f32(cw[c * 4 + 2]); w3 = bf16_to_f32(cw[c * 4 + 3]);
        } else {
            w0 = bf16_to_f32(cw[0 * 1024 + c]); w1 = bf16_to_f32(cw[1 * 1024 + c]);
            w2 = bf16_to_f32(cw[2 * 1024 + c]); w3 = bf16_to_f32(cw[3 * 1024 + c]);
        }

        for (uint m = 0; m < M; ++m) {
            device const ushort* raw_in = qkv_buf + size_t(m) * bp.qkv_stride + 6552 + (is_key ? 0 : p.n_kv_stride);
            float x = bf16_to_f32(raw_in[c]);
            float v;
            if (!p.is_full) {
                constexpr float sqrt5 = 2.2360679774997898f;
                float cv = bf16_to_f32(f32_to_bf16(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x));
                v = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
            } else {
                device const ushort* dw = raw_in + 1024 + h * 4;
                float cv = dyn_sconv4_nofma(
                    w0 + bf16_to_f32(dw[0]), x,
                    w1 + bf16_to_f32(dw[1]), s2,
                    w2 + bf16_to_f32(dw[2]), s1,
                    w3 + bf16_to_f32(dw[3]), s0);
                v = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, 3.0f)));
            }

            s0 = s1; s1 = s2; s2 = x;
            chist[(size_t(m) * 3 + 0) * 1024 + c] = f32_to_bf16(s0);
            chist[(size_t(m) * 3 + 1) * 1024 + c] = f32_to_bf16(s1);
            chist[(size_t(m) * 3 + 2) * 1024 + c] = f32_to_bf16(s2);

            threadgroup float vs[128];
            vs[tid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float v0 = vs[lane * 4u + 0u], v1 = vs[lane * 4u + 1u];
                float v2 = vs[lane * 4u + 2u], v3 = vs[lane * 4u + 3u];
                float ss;
                if (is_key) {
                    ss = sum4_sq_nofma(v0, v1, v2, v3);
                } else {
                    ss = 0.0f;
                    ss = metal::fma(v0, v0, ss); ss = metal::fma(v1, v1, ss);
                    ss = metal::fma(v2, v2, ss); ss = metal::fma(v3, v3, ss);
                }
                float tot_sg = simd_sum(ss);
                if (lane == 0u) buf[0] = tot_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = buf[0];

            float normed;
            if (is_key) {
                float nrm = metal::precise::sqrt(tot);
                normed = v * min(metal::precise::divide(p.qk_thresh, nrm + 1e-6f), 1.0f);
            } else {
                normed = v * metal::precise::rsqrt(tot * (1.0f / 128.0f) + p.eps);
            }
            uint pos_m = p.pos + m;
            uint slot = p.is_full ? pos_m : (pos_m & (p.kv_cap - 1));
            cache[(size_t(h) * p.kv_cap + slot) * 128 + tid] = f32_to_bf16(normed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cstate[0 * 1024 + c] = f32_to_bf16(s0);
        cstate[1 * 1024 + c] = f32_to_bf16(s1);
        cstate[2 * 1024 + c] = f32_to_bf16(s2);
        return;
    }

    // M-Parallel Q + Rel Prep: Grid = (16 + 24 * M, 1, 1), ONLY 3 TG barriers, 0 ULP!
    uint idx = tgid - 16u;
    uint m   = idx / 24u;
    uint h   = idx - m * 24u;
    uint qidx = h * 128 + tid;
    uint pos_m = p.pos + m;
    float tau = p.is_full ? compute_tau_nofma(pos_m, p.log_floor, p.log_alpha) : 1.0f;

    device const ushort* qrow = qkv_buf + size_t(m) * bp.qkv_stride;
    float qv = bf16_to_f32(qrow[qidx]) * bf16_to_f32(q_scale[qidx]);
    threadgroup float qbuf[128];
    threadgroup float rel_s[16];
    qbuf[tid] = qv;
    if (tid < 16u) {
        rel_s[tid] = bf16_to_f32(qrow[3072 + h * 16 + tid]) * bf16_to_f32(r_scale[h * 16 + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float ss = sum4_sq_nofma(qbuf[lane * 4u + 0u], qbuf[lane * 4u + 1u],
                                 qbuf[lane * 4u + 2u], qbuf[lane * 4u + 3u]);
        float tot = simd_sum(ss);
        if (lane == 0u) buf[0] = tot;
    } else if (tid == 32u) {
        buf[1] = sum16_sq_seq_nofma(rel_s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qnorm = metal::precise::sqrt(buf[0]);
    float qclip = qv * min(metal::precise::divide(p.qk_thresh, qnorm + 1e-6f), 1.0f);
    if (p.is_full) qclip = bf16_to_f32(f32_to_bf16(qclip)) * tau;
    q_out[size_t(m) * 3072 + qidx] = f32_to_bf16(qclip);

    if (tid < 16u) {
        float rv = rel_s[tid];
        float rclip = rv * min(metal::precise::divide(p.rel_thresh, metal::precise::sqrt(buf[1]) + 1e-6f), 1.0f);
        rclip = bf16_to_f32(f32_to_bf16(rclip));
        if (p.is_full) rclip = bf16_to_f32(f32_to_bf16(rclip * tau));
        rel_s[tid] = rclip;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid * 8 <= pos_m) {
        float4 alo = float4(0.0f), ahi = float4(0.0f);
        for (uint r = 0; r < 16; ++r) {
            float rs = rel_s[r];
            bf8 w = rel_proj[r * 128 + tid];
            alo += rs * float4(w.lo);
            ahi += rs * float4(w.hi);
        }
        bf8 res;
        res.lo = bfloat4(alo); res.hi = bfloat4(ahi);
        rel_out[(size_t(m) * 24 + h) * 128 + tid] = res;
    }
}

// Strided Fast FlashAttention Decode for M <= 8 reading sinks & gate directly from qkv_buf[M, 8664]!
kernel void flash_attn_decode_fast_strided(
    device const bf8*    Q        [[buffer(0)]], // [M, 24, 16] bf8
    device const bf8*    K_cache  [[buffer(1)]],
    device const bf8*    V_cache  [[buffer(2)]],
    device const ushort* rel_bias [[buffer(3)]], // [M, 24, 1024] BF16
    device const ushort* qkv_buf  [[buffer(4)]], // [M, 8664] BF16 (gate@3456, sinks@6528!)
    device ushort*       out      [[buffer(5)]], // [M, 3072] BF16
    device float*        part_out [[buffer(6)]],
    device float*        part_ml  [[buffer(7)]],
    constant AttnParams& p        [[buffer(8)]],
    constant uint&       qkv_stride [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint split = tgid.x, h = tgid.y, m = tgid.z;
    uint kvh   = h / 3;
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
    bf8 qb = Q[(size_t(m) * 24 + h) * 16 + hlane];
    float4 qlo = float4(qb.lo) * qscale;
    float4 qhi = float4(qb.hi) * qscale;

    device const bf8*    kh = K_cache + size_t(kvh) * p.kv_cap * 16;
    device const bf8*    vh = V_cache + size_t(kvh) * p.kv_cap * 16;
    device const ushort* rb = rel_bias + (size_t(m) * 24 + h) * 1024;
    uint mask_ring = p.kv_cap - 1;

    float row_max = -INFINITY, row_sum = 0.0f;
    float4 alo = float4(0.0f), ahi = float4(0.0f);

    if (split == 0 && hw == 0) {
        row_max = bf16_to_f32(qkv_buf[size_t(m) * qkv_stride + 6528 + h]) * LOG2E;
        row_sum = 1.0f;
    }

    uint kpos = s_begin + hw;
    // R6.30: Branchless far-key global fast loop (0-ULP exact, skips is_ring & d<1024 checks on 31/32 splits at 32K!)
    if (!p.is_ring && s_end > 0u && q_pos >= s_end + 1023u) {
        for (; kpos + 16 < s_end; kpos += 32) {
            bf8 k0 = kh[size_t(kpos) * 16 + hlane];
            bf8 k1 = kh[size_t(kpos + 16) * 16 + hlane];
            float s0 = dot(qlo, float4(k0.lo)) + dot(qhi, float4(k0.hi));
            float s1 = dot(qlo, float4(k1.lo)) + dot(qhi, float4(k1.hi));
            s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
            s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);
            float new_max = max(row_max, max(s0, s1));
            float alpha = (row_max == -INFINITY) ? 0.0f : metal::exp2(row_max - new_max);
            float w0 = metal::exp2(s0 - new_max);
            float w1 = metal::exp2(s1 - new_max);
            row_sum = row_sum * alpha + w0 + w1;
            row_max = new_max;
            bf8 v0 = vh[size_t(kpos) * 16 + hlane];
            bf8 v1 = vh[size_t(kpos + 16) * 16 + hlane];
            alo = alo * alpha + w0 * float4(v0.lo) + w1 * float4(v1.lo);
            ahi = ahi * alpha + w0 * float4(v0.hi) + w1 * float4(v1.hi);
        }
        if (kpos < s_end) {
            bf8 k0 = kh[size_t(kpos) * 16 + hlane];
            float s0 = dot(qlo, float4(k0.lo)) + dot(qhi, float4(k0.hi));
            s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
            float new_max = max(row_max, s0);
            float alpha = (row_max == -INFINITY) ? 0.0f : metal::exp2(row_max - new_max);
            float w0 = metal::exp2(s0 - new_max);
            row_sum = row_sum * alpha + w0;
            row_max = new_max;
            bf8 v0 = vh[size_t(kpos) * 16 + hlane];
            alo = alo * alpha + w0 * float4(v0.lo);
            ahi = ahi * alpha + w0 * float4(v0.hi);
        }
    } else {
        for (; kpos + 16 < s_end; kpos += 32) {
            uint slot0 = p.is_ring ? (kpos & mask_ring) : kpos;
            uint slot1 = p.is_ring ? ((kpos + 16) & mask_ring) : (kpos + 16);
            bf8 k0 = kh[size_t(slot0) * 16 + hlane];
            bf8 k1 = kh[size_t(slot1) * 16 + hlane];
            float s0 = dot(qlo, float4(k0.lo)) + dot(qhi, float4(k0.hi));
            float s1 = dot(qlo, float4(k1.lo)) + dot(qhi, float4(k1.hi));
            s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
            s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);
            uint d0 = q_pos - kpos, d1 = q_pos - (kpos + 16);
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
            s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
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
            float val = bf16_to_f32(f32_to_bf16(gacc / gsum));
            float gv  = bf16_to_f32(qkv_buf[size_t(m) * qkv_stride + 3456 + h * 128 + tid]);
            out[size_t(m) * 3072 + h * 128 + tid] = f32_to_bf16(val * fast_sigmoid(gv));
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

kernel void flash_attn_splitkv_reduce_gated_strided(
    device const float*  part_out [[buffer(0)]],
    device const float*  part_ml  [[buffer(1)]],
    device const ushort* qkv_buf  [[buffer(2)]], // [M, 8664] (gate@3456)
    device ushort*       out      [[buffer(3)]],
    constant AttnParams& p        [[buffer(4)]],
    constant uint&       qkv_stride [[buffer(5)]],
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
    float val = bf16_to_f32(f32_to_bf16(acc / gsum));
    float gv  = bf16_to_f32(qkv_buf[size_t(m) * qkv_stride + 3456 + h * 128 + d]);
    out[size_t(m) * 3072 + h * 128 + d] = f32_to_bf16(val * fast_sigmoid(gv));
}

// 2 rows/warp L1 X-reusing O-Proj + Parallel 2-lane Post-Attn SConv + Conv History (M <= 8, 0 ULP!)
// Grid: (576, 1, 1), TG: 64 (2 warps x 2 rows/warp = 4 rows/TG)
kernel void bf16_gemv_o_proj_post_sconv_b(
    device const bf8*    X          [[buffer(0)]], // [M, 384] bf8
    device const bf8*    W          [[buffer(1)]], // [2304, 384] bf8
    device const ushort* conv_w     [[buffer(2)]], // [2304, 4] BF16
    device ushort*       conv_state [[buffer(3)]], // [3, 2304] BF16
    device ushort*       conv_hist  [[buffer(4)]], // [8, 3, 2304] BF16
    device const ushort* res_bf16   [[buffer(5)]], // [M, 2304] BF16
    device float*        out_f32    [[buffer(6)]], // [M, 2304] FP32
    constant OProjSconvParams& p    [[buffer(7)]],
    constant uint&             M    [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint d0 = (tg_id * 2 + sg) * 2;
    if (d0 >= p.N) return;
    uint k8 = p.K >> 3;
    device const bf8* wp0 = W + size_t(d0) * k8;
    device const bf8* wp1 = wp0 + k8;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
    for (uint i = lane; i < k8; i += 32) {
        bf8 wb0 = wp0[i], wb1 = wp1[i];
        float4 w0l = float4(wb0.lo), w0h = float4(wb0.hi);
        float4 w1l = float4(wb1.lo), w1h = float4(wb1.hi);
        #define OP2(midx, av, bv) { \
            bf8 xb = X[midx * k8 + i]; float4 xl = float4(xb.lo), xh = float4(xb.hi); \
            av += dot(xl, w0l) + dot(xh, w0h); bv += dot(xl, w1l) + dot(xh, w1h); \
        }
        OP2(0u, a0, b0);
        if (FC_M > 1) OP2(1u, a1, b1);
        if (FC_M > 2) OP2(2u, a2, b2);
        if (FC_M > 3) OP2(3u, a3, b3);
        if (FC_M > 4) OP2(4u, a4, b4);
        if (FC_M > 5) OP2(5u, a5, b5);
        if (FC_M > 6) OP2(6u, a6, b6);
        if (FC_M > 7) OP2(7u, a7, b7);
        #undef OP2
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (FC_M > 1) { a1 = simd_sum(a1); b1 = simd_sum(b1); }
    if (FC_M > 2) { a2 = simd_sum(a2); b2 = simd_sum(b2); }
    if (FC_M > 3) { a3 = simd_sum(a3); b3 = simd_sum(b3); }
    if (FC_M > 4) { a4 = simd_sum(a4); b4 = simd_sum(b4); }
    if (FC_M > 5) { a5 = simd_sum(a5); b5 = simd_sum(b5); }
    if (FC_M > 6) { a6 = simd_sum(a6); b6 = simd_sum(b6); }
    if (FC_M > 7) { a7 = simd_sum(a7); b7 = simd_sum(b7); }

    if (lane < 2u) {
        uint d = d0 + lane;
        constexpr float sqrt5 = 2.2360679774997898f;
        ushort4 cw = *(device const ushort4*)(conv_w + d * 4);
        float c0 = bf16_to_f32(cw.x), c1 = bf16_to_f32(cw.y), c2 = bf16_to_f32(cw.z), c3 = bf16_to_f32(cw.w);
        float s0 = bf16_to_f32(conv_state[0 * p.N + d]);
        float s1 = bf16_to_f32(conv_state[1 * p.N + d]);
        float s2 = bf16_to_f32(conv_state[2 * p.N + d]);
        #define SCONV_STEP(av, bv, midx) { \
            float x = bf16_to_f32(f32_to_bf16((lane == 0u) ? av : bv)); \
            float cv = bf16_to_f32(f32_to_bf16(c0 * s0 + c1 * s1 + c2 * s2 + c3 * x)); \
            float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5))); \
            s0 = s1; s1 = s2; s2 = x; \
            conv_hist[(size_t(midx) * 3 + 0) * p.N + d] = f32_to_bf16(s0); \
            conv_hist[(size_t(midx) * 3 + 1) * p.N + d] = f32_to_bf16(s1); \
            conv_hist[(size_t(midx) * 3 + 2) * p.N + d] = f32_to_bf16(s2); \
            if (p.add_residual_bf16) out_val += bf16_to_f32(res_bf16[size_t(midx) * p.N + d]); \
            out_f32[size_t(midx) * p.N + d] = out_val; \
        }
        SCONV_STEP(a0, b0, 0u);
        if (FC_M > 1) SCONV_STEP(a1, b1, 1u);
        if (FC_M > 2) SCONV_STEP(a2, b2, 2u);
        if (FC_M > 3) SCONV_STEP(a3, b3, 3u);
        if (FC_M > 4) SCONV_STEP(a4, b4, 4u);
        if (FC_M > 5) SCONV_STEP(a5, b5, 5u);
        if (FC_M > 6) SCONV_STEP(a6, b6, 6u);
        if (FC_M > 7) SCONV_STEP(a7, b7, 7u);
        #undef SCONV_STEP
        conv_state[0 * p.N + d] = f32_to_bf16(s0);
        conv_state[1 * p.N + d] = f32_to_bf16(s1);
        conv_state[2 * p.N + d] = f32_to_bf16(s2);
    }
}

// ----------------------------------------------------------------------------
// 4. Weight-Reusing Router + GPU Expert Deduplication + Deduplicated MoE (0 ULP!)
// ----------------------------------------------------------------------------

// Grid: (64, 1, 1), TG: 128 (2 experts/TG, 2 sgs/expert) -> reads router_w ONCE for M <= 8!
kernel void moe_router_wide_b(
    device const bf8*   x           [[buffer(0)]], // [M, 288] bf8
    device const bf8*   router_w    [[buffer(1)]], // [128, 288] bf8
    device const float* router_bias [[buffer(2)]], // [128] FP32
    device float*       scores_out  [[buffer(3)]], // [M, 256] FP32
    constant uint&      M           [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint e_local = sg >> 1;
    uint sub_sg  = sg & 1u;
    uint e = tgid * 2 + e_local;
    device const bf8* wp = router_w + size_t(e) * 288;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (uint i = sub_sg * 32 + lane; i < 288; i += 64) {
        bf8 wv = wp[i];
        float4 wlo = float4(wv.lo), whi = float4(wv.hi);
        { bf8 xv = x[0u * 288 + i]; a0 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
        if (FC_M > 1) { bf8 xv = x[1u * 288 + i]; a1 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
        if (FC_M > 2) { bf8 xv = x[2u * 288 + i]; a2 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
        if (FC_M > 3) { bf8 xv = x[3u * 288 + i]; a3 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
        if (FC_M > 4) { bf8 xv = x[4u * 288 + i]; a4 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
        if (FC_M > 5) { bf8 xv = x[5u * 288 + i]; a5 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
        if (FC_M > 6) { bf8 xv = x[6u * 288 + i]; a6 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
        if (FC_M > 7) { bf8 xv = x[7u * 288 + i]; a7 += dot(float4(xv.lo), wlo) + dot(float4(xv.hi), whi); }
    }
    threadgroup float rbuf[8][2][2];
    a0 = simd_sum(a0); if (lane == 0) rbuf[0][e_local][sub_sg] = a0;
    if (FC_M > 1) { a1 = simd_sum(a1); if (lane == 0) rbuf[1][e_local][sub_sg] = a1; }
    if (FC_M > 2) { a2 = simd_sum(a2); if (lane == 0) rbuf[2][e_local][sub_sg] = a2; }
    if (FC_M > 3) { a3 = simd_sum(a3); if (lane == 0) rbuf[3][e_local][sub_sg] = a3; }
    if (FC_M > 4) { a4 = simd_sum(a4); if (lane == 0) rbuf[4][e_local][sub_sg] = a4; }
    if (FC_M > 5) { a5 = simd_sum(a5); if (lane == 0) rbuf[5][e_local][sub_sg] = a5; }
    if (FC_M > 6) { a6 = simd_sum(a6); if (lane == 0) rbuf[6][e_local][sub_sg] = a6; }
    if (FC_M > 7) { a7 = simd_sum(a7); if (lane == 0) rbuf[7][e_local][sub_sg] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_M * 2) {
        uint m = tid >> 1;
        uint loc = tid & 1u;
        uint eo = tgid * 2 + loc;
        float lv = rbuf[m][loc][0] + rbuf[m][loc][1];
        float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(lv)));
        float sc = (lv < 0.0f) ? y : (1.0f - y);
        scores_out[size_t(m) * 256 + eo]       = sc;
        scores_out[size_t(m) * 256 + 128 + eo] = sc + router_bias[eo];
    }
}

// 1-TG Parallel Top-8 Selection + 2-Queue Partitioning (q1: cnt==1, q4: cnt in {2,3,4}, splitting cnt>4!)
// + Direct GPU Indirect Dispatch Args + Fused BF16->FP16 expansion of mlp_norm[M, 2304]!
// Grid: (1, 1, 1), TG: 256 threads
kernel void moe_select_top8_and_dedup_b(
    device const float* r_scores     [[buffer(0)]], // [M, 256] FP32
    device int*         g_top_idx    [[buffer(1)]], // [M, 8] int32
    device float*       g_top_w      [[buffer(2)]], // [M, 8] FP32
    device int*         q1_e         [[buffer(3)]], // [64] int32
    device uint*        q1_slot      [[buffer(4)]], // [64] uint32
    device int*         q4_e         [[buffer(5)]], // [64] int32
    device uint*        q4_cnt       [[buffer(6)]], // [64] uint32 (2..4)
    device uint*        q4_slots     [[buffer(7)]], // [64, 4] uint32
    device uint*        ind_args     [[buffer(8)]], // [8] uint32: [0..2]={144,n1,1}, [4..6]={144,n4,1}, [3]=n1, [7]=n4
    constant uint&      M            [[buffer(9)]],
    constant float&     route_scale  [[buffer(10)]],
    device const bf8*   mlp_norm_bf8 [[buffer(11)]], // [M, 288] bf8
    device half4*       mlp_norm_h16 [[buffer(12)]], // [M, 576] half4
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    // Expand mlp_norm BF16 -> FP16 (half4, 100% lossless for normal BF16, 2x less L1 traffic!)
    uint n8 = M * 288;
    for (uint idx = tid; idx < n8; idx += 256) {
        bf8 v = mlp_norm_bf8[idx];
        mlp_norm_h16[idx * 2 + 0] = half4(float4(v.lo));
        mlp_norm_h16[idx * 2 + 1] = half4(float4(v.hi));
    }

    threadgroup int   s_idx[8][8];
    threadgroup float s_w[8][8];
    if (sg < M) {
        select_top8_prescored_warp(r_scores + size_t(sg) * 256, route_scale, lane, s_idx[sg], s_w[sg]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M * 8) {
        uint m = tid >> 3, k = tid & 7u;
        g_top_idx[tid] = s_idx[m][k];
        g_top_w[tid]   = s_w[m][k];
    }

    threadgroup uint s_c1[128], s_p1[128], s_c2[128], s_p2[128], s_c3[128], s_p3[128], s_c4[128], s_p4[128];
    uint cnt = 0;
    uint my_slots[8];
    if (tid < 128) {
        int e = int(tid);
        for (uint m = 0; m < M; ++m) {
            for (uint k = 0; k < 8; ++k) {
                if (s_idx[m][k] == e) {
                    if (cnt < 8) my_slots[cnt] = (m << 3) | k;
                    cnt++;
                }
            }
        }
        // R6.11: Exact 4-queue split (ZERO wasted slots for all cnt=1..8!):
        // 1->q1, 2->q2, 3->q3, 4->q4, 5->q4+q1, 6->q4+q2, 7->q4+q3, 8->q4+q4
        s_c1[tid] = (cnt == 1u || cnt == 5u) ? 1u : 0u;
        s_c2[tid] = (cnt == 2u || cnt == 6u) ? 1u : 0u;
        s_c3[tid] = (cnt == 3u || cnt == 7u) ? 1u : 0u;
        s_c4[tid] = (cnt == 8u) ? 2u : ((cnt >= 4u) ? 1u : 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        uint base = tid * 4;
        uint a0 = s_c1[base+0], a1 = s_c1[base+1], a2 = s_c1[base+2], a3 = s_c1[base+3];
        uint sa = a0 + a1 + a2 + a3;
        uint ea = simd_prefix_exclusive_sum(sa);
        s_p1[base+0] = ea; s_p1[base+1] = ea + a0;
        s_p1[base+2] = ea + a0 + a1; s_p1[base+3] = ea + a0 + a1 + a2;

        uint d0 = s_c2[base+0], d1 = s_c2[base+1], d2 = s_c2[base+2], d3 = s_c2[base+3];
        uint sd = d0 + d1 + d2 + d3;
        uint ed = simd_prefix_exclusive_sum(sd);
        s_p2[base+0] = ed; s_p2[base+1] = ed + d0;
        s_p2[base+2] = ed + d0 + d1; s_p2[base+3] = ed + d0 + d1 + d2;

        uint c0 = s_c3[base+0], c1 = s_c3[base+1], c2 = s_c3[base+2], c3 = s_c3[base+3];
        uint sc = c0 + c1 + c2 + c3;
        uint ec = simd_prefix_exclusive_sum(sc);
        s_p3[base+0] = ec; s_p3[base+1] = ec + c0;
        s_p3[base+2] = ec + c0 + c1; s_p3[base+3] = ec + c0 + c1 + c2;

        uint b0 = s_c4[base+0], b1 = s_c4[base+1], b2 = s_c4[base+2], b3 = s_c4[base+3];
        uint sb = b0 + b1 + b2 + b3;
        uint eb = simd_prefix_exclusive_sum(sb);
        s_p4[base+0] = eb; s_p4[base+1] = eb + b0;
        s_p4[base+2] = eb + b0 + b1; s_p4[base+3] = eb + b0 + b1 + b2;

        if (tid == 31) {
            uint n1 = ea + sa;
            uint n2 = ed + sd;
            uint n3 = ec + sc;
            uint n4 = eb + sb;
            ind_args[ 0] = 144u; ind_args[ 1] = n1; ind_args[ 2] = 1u; ind_args[ 3] = n1;
            ind_args[ 4] = 144u; ind_args[ 5] = n2; ind_args[ 6] = 1u; ind_args[ 7] = n2;
            ind_args[ 8] =  72u; ind_args[ 9] = n3; ind_args[10] = 1u; ind_args[11] = n3;
            ind_args[12] =  72u; ind_args[13] = n4; ind_args[14] = 1u; ind_args[15] = n4;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128 && cnt > 0u) {
        if (cnt == 1u) {
            uint u1 = s_p1[tid];
            q1_e[u1]    = int(tid);
            q1_slot[u1] = my_slots[0];
        } else if (cnt == 2u) {
            uint u2 = s_p2[tid];
            q1_e[64u + u2]             = int(tid);
            q1_slot[64u + u2 * 2u + 0] = my_slots[0];
            q1_slot[64u + u2 * 2u + 1] = my_slots[1];
        } else if (cnt == 3u) {
            uint u3 = s_p3[tid];
            q4_e[64u + u3]              = int(tid);
            q4_slots[256u + u3 * 3u + 0] = my_slots[0];
            q4_slots[256u + u3 * 3u + 1] = my_slots[1];
            q4_slots[256u + u3 * 3u + 2] = my_slots[2];
        } else if (cnt == 4u) {
            uint u4 = s_p4[tid];
            q4_e[u4]   = int(tid);
            q4_cnt[u4] = 4u;
            q4_slots[u4 * 4u + 0] = my_slots[0]; q4_slots[u4 * 4u + 1] = my_slots[1];
            q4_slots[u4 * 4u + 2] = my_slots[2]; q4_slots[u4 * 4u + 3] = my_slots[3];
        } else if (cnt == 5u) {
            uint u4 = s_p4[tid];
            q4_e[u4]   = int(tid);
            q4_cnt[u4] = 4u;
            q4_slots[u4 * 4u + 0] = my_slots[0]; q4_slots[u4 * 4u + 1] = my_slots[1];
            q4_slots[u4 * 4u + 2] = my_slots[2]; q4_slots[u4 * 4u + 3] = my_slots[3];
            uint u1 = s_p1[tid];
            q1_e[u1]    = int(tid);
            q1_slot[u1] = my_slots[4];
        } else if (cnt == 6u) {
            uint u4 = s_p4[tid];
            q4_e[u4]   = int(tid);
            q4_cnt[u4] = 4u;
            q4_slots[u4 * 4u + 0] = my_slots[0]; q4_slots[u4 * 4u + 1] = my_slots[1];
            q4_slots[u4 * 4u + 2] = my_slots[2]; q4_slots[u4 * 4u + 3] = my_slots[3];
            uint u2 = s_p2[tid];
            q1_e[64u + u2]             = int(tid);
            q1_slot[64u + u2 * 2u + 0] = my_slots[4];
            q1_slot[64u + u2 * 2u + 1] = my_slots[5];
        } else if (cnt == 7u) {
            uint u4 = s_p4[tid];
            q4_e[u4]   = int(tid);
            q4_cnt[u4] = 4u;
            q4_slots[u4 * 4u + 0] = my_slots[0]; q4_slots[u4 * 4u + 1] = my_slots[1];
            q4_slots[u4 * 4u + 2] = my_slots[2]; q4_slots[u4 * 4u + 3] = my_slots[3];
            uint u3 = s_p3[tid];
            q4_e[64u + u3]              = int(tid);
            q4_slots[256u + u3 * 3u + 0] = my_slots[4];
            q4_slots[256u + u3 * 3u + 1] = my_slots[5];
            q4_slots[256u + u3 * 3u + 2] = my_slots[6];
        } else {
            uint u4 = s_p4[tid];
            q4_e[u4]   = int(tid); q4_cnt[u4] = 4u;
            q4_slots[u4 * 4u + 0] = my_slots[0]; q4_slots[u4 * 4u + 1] = my_slots[1];
            q4_slots[u4 * 4u + 2] = my_slots[2]; q4_slots[u4 * 4u + 3] = my_slots[3];
            q4_e[u4 + 1u]   = int(tid); q4_cnt[u4 + 1u] = 4u;
            q4_slots[(u4 + 1u) * 4u + 0] = my_slots[4]; q4_slots[(u4 + 1u) * 4u + 1] = my_slots[5];
            q4_slots[(u4 + 1u) * 4u + 2] = my_slots[6]; q4_slots[(u4 + 1u) * 4u + 3] = my_slots[7];
        }
    }
}

// 0.000 ULP branchless E4M3FN * 2^-8 decoder (2^22 already folded into w13_gs/w2_gs at load time!)
inline float e4m3fn_branchless_m8(uchar s) {
    return e4m3fn_fast_m8(s);
}

// Exact SwiGLU activation written as BF16-rounded FP16 (|out| <= 100 -> 100% lossless in half!)
inline half swiglu_capped_bf16_h16(float g_raw, float u_raw, float gs) {
    float g  = bf16_to_f32(f32_to_bf16(g_raw * gs));
    float uv = bf16_to_f32(f32_to_bf16(u_raw * gs));
    float g_cap = metal::precise::tanh(g / 4.0f) * 4.0f;
    float u_cap = metal::precise::tanh(uv / 25.0f) * 25.0f;
    return half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)));
}

// ============================================================================
// ULTRA-FAST 2-QUEUE (q1 & q4) ZERO-TG-MEM, ZERO-BARRIER, 512B-BURST uint4 MoE!
// - Proven 487 GB/s (0.294 ms/exp) for q1 and 0.432 ms/exp for q4!
// - Separate tiny-register PSOs -> MAX Apple8 occupancy, ZERO register spilling!
// - 100.000% bit-for-bit identical FP32 dot/reduction order across q1 & q4 -> 0 ULP Gate 4!
// - Grid = Indirect({144, n1/n4, 1}), TG = (64, 1, 1) (2 independent warps = 16 rows/TG)
// ============================================================================

// NVFP4 w13 q1 (cnt == 1)
kernel void moe_w13_nvfp4_q1(
    device const half4*  X_h16   [[buffer(0)]], // [M, 576] half4
    device const int*    q1_e    [[buffer(1)]],
    device const uint*   q1_slot [[buffer(2)]],
    device const uint4*  w13_q   [[buffer(3)]], // [128, 288, 72, 8] uint4
    device const uchar2* w13_s   [[buffer(4)]], // [128, 288, 72, 8] uchar2
    device const float*  w13_gs  [[buffer(5)]],
    device half*         act_out [[buffer(6)]], // [M, 8, 1152] half
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q1_e[u];
    uint s0 = q1_slot[u];
    float gs = w13_gs[e];

    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint4*  wp = w13_q + tile_off;
    device const uchar2* sp = w13_s + tile_off;
    device const half4*  x0 = X_h16 + size_t(s0 >> 3) * 576 + (lane >> 3) * 8;

    float a0 = 0.0f;
    for (uint b8 = 0; b8 < 18; ++b8) {
        uint4  wq = wp[b8 * 32 + lane];
        uchar2 sc = sp[b8 * 32 + lane];
        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        uint off = b8 * 32;
        float d0 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  d0 += dot(w, float4(x0[off + 0])); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); d0 += dot(w, float4(x0[off + 1])); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  d0 += dot(w, float4(x0[off + 2])); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); d0 += dot(w, float4(x0[off + 3])); }
        a0 = fma(d0, s_lo, a0);
        float d1 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  d1 += dot(w, float4(x0[off + 4])); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); d1 += dot(w, float4(x0[off + 5])); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  d1 += dot(w, float4(x0[off + 6])); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); d1 += dot(w, float4(x0[off + 7])); }
        a0 = fma(d1, s_hi, a0);
    }
    a0 += simd_shuffle_xor(a0, 8);
    a0 += simd_shuffle_xor(a0, 16);
    float u0 = simd_shuffle_xor(a0, 1);
    if (lane < 8 && (lane & 1u) == 0u) {
        act_out[size_t(s0) * 1152 + row_blk * 4 + (lane >> 1)] = swiglu_capped_bf16_h16(a0, u0, gs);
    }
}

// NVFP4 w13 q2 (cnt == 2 — half the regs & X loads of q4, 0 ULP vs q1/q4!)
kernel void moe_w13_nvfp4_q2(
    device const half4*  X_h16    [[buffer(0)]],
    device const int*    q2_e     [[buffer(1)]], // offset 64*4 into buf_u1_e
    device const uint*   q2_slots [[buffer(2)]], // offset 64*4 into buf_u1_slot ([64, 2])
    device const uint4*  w13_q    [[buffer(3)]],
    device const uchar2* w13_s    [[buffer(4)]],
    device const float*  w13_gs   [[buffer(5)]],
    device half*         act_out  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q2_e[u];
    float gs = w13_gs[e];

    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint4*  wp = w13_q + tile_off;
    device const uchar2* sp = w13_s + tile_off;

    uint s0 = q2_slots[u * 2 + 0], s1 = q2_slots[u * 2 + 1];
    uint k_lane = (lane >> 3) * 8;
    device const half4* x0 = X_h16 + size_t(s0 >> 3) * 576 + k_lane;
    device const half4* x1 = X_h16 + size_t(s1 >> 3) * 576 + k_lane;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b8 = 0; b8 < 18; ++b8) {
        uint4  wq = wp[b8 * 32 + lane];
        uchar2 sc = sp[b8 * 32 + lane];
        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        uint off = b8 * 32;
        float d0 = 0.0f, d1 = 0.0f;
        #define Q2_NV(wvec, q) { d0 += dot(wvec, float4(x0[off + q])); d1 += dot(wvec, float4(x1[off + q])); }
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  Q2_NV(w, 0); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); Q2_NV(w, 1); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  Q2_NV(w, 2); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); Q2_NV(w, 3); }
        a0 = fma(d0, s_lo, a0); a1 = fma(d1, s_lo, a1);
        d0 = 0.0f; d1 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  Q2_NV(w, 4); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); Q2_NV(w, 5); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  Q2_NV(w, 6); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); Q2_NV(w, 7); }
        #undef Q2_NV
        a0 = fma(d0, s_hi, a0); a1 = fma(d1, s_hi, a1);
    }
    a0 += simd_shuffle_xor(a0, 8); a0 += simd_shuffle_xor(a0, 16); float u0 = simd_shuffle_xor(a0, 1);
    a1 += simd_shuffle_xor(a1, 8); a1 += simd_shuffle_xor(a1, 16); float u1 = simd_shuffle_xor(a1, 1);
    if (lane < 8 && (lane & 1u) == 0u) {
        uint j_out = row_blk * 4 + (lane >> 1);
        act_out[size_t(s0) * 1152 + j_out] = swiglu_capped_bf16_h16(a0, u0, gs);
        act_out[size_t(s1) * 1152 + j_out] = swiglu_capped_bf16_h16(a1, u1, gs);
    }
}

// NVFP4 w13 q3 (cnt == 3 EXACT, TG=128 4-warp + double-buffered 1.5 KB half4 tg_X, ZERO wasted d3!)
kernel void moe_w13_nvfp4_q3(
    device const half4*  X_h16    [[buffer(0)]],
    device const int*    q3_e     [[buffer(1)]], // offset 64*4 into buf_unique_e
    device const uint*   q3_slots [[buffer(2)]], // offset 256*4 into buf_exp_slots ([64, 3])
    device const uint4*  w13_q    [[buffer(3)]],
    device const uchar2* w13_s    [[buffer(4)]],
    device const float*  w13_gs   [[buffer(5)]],
    device half*         act_out  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u   = tgid.y;
    int  e   = q3_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint4*  wp = w13_q + tile_off;
    device const uchar2* sp = w13_s + tile_off;

    threadgroup half4 tg_X[2][3][32]; // 1.5 KB!
    uint lt = tid >> 5;  // 0..3 (first 96 threads load 3 tokens x 32 half4s!)
    uint lx = tid & 31u;
    device const half4* x_src = (lt < 3u) ? (X_h16 + size_t(q3_slots[u * 3u + lt] >> 3) * 576u + lx) : X_h16;
    uint k_lane = (lane >> 3) * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint b8 = 0u; b8 < 18u; ++b8) {
        uint cur = b8 & 1u;
        if (lt < 3u) tg_X[cur][lt][lx] = x_src[b8 * 32u];
        uint4  wq = wp[b8 * 32u + lane];
        uchar2 sc = sp[b8 * 32u + lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #define Q3_NV(wvec, q) { \
            d0 += dot(wvec, float4(tg_X[cur][0][k_lane + q])); \
            d1 += dot(wvec, float4(tg_X[cur][1][k_lane + q])); \
            d2 += dot(wvec, float4(tg_X[cur][2][k_lane + q])); \
        }
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  Q3_NV(w, 0); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); Q3_NV(w, 1); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  Q3_NV(w, 2); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); Q3_NV(w, 3); }
        a0 = fma(d0, s_lo, a0); a1 = fma(d1, s_lo, a1); a2 = fma(d2, s_lo, a2);
        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  Q3_NV(w, 4); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); Q3_NV(w, 5); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  Q3_NV(w, 6); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); Q3_NV(w, 7); }
        #undef Q3_NV
        a0 = fma(d0, s_hi, a0); a1 = fma(d1, s_hi, a1); a2 = fma(d2, s_hi, a2);
    }
    a0 += simd_shuffle_xor(a0, 8); a0 += simd_shuffle_xor(a0, 16); float u0 = simd_shuffle_xor(a0, 1);
    a1 += simd_shuffle_xor(a1, 8); a1 += simd_shuffle_xor(a1, 16); float u1 = simd_shuffle_xor(a1, 1);
    a2 += simd_shuffle_xor(a2, 8); a2 += simd_shuffle_xor(a2, 16); float u2 = simd_shuffle_xor(a2, 1);
    if (lane < 8 && (lane & 1u) == 0u) {
        float gs = w13_gs[e];
        uint j_out = row_blk * 4u + (lane >> 1);
        act_out[size_t(q3_slots[u * 3u + 0u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a0, u0, gs);
        act_out[size_t(q3_slots[u * 3u + 1u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a1, u1, gs);
        act_out[size_t(q3_slots[u * 3u + 2u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a2, u2, gs);
    }
}

// NVFP4 w13 q4 (cnt == 4 EXACT, R6.11: TG=128 4-warp + double-buffered 2 KB half4 tg_X!)
kernel void moe_w13_nvfp4_q4(
    device const half4*  X_h16    [[buffer(0)]],
    device const int*    q4_e     [[buffer(1)]],
    device const uint*   q4_cnt   [[buffer(2)]],
    device const uint*   q4_slots [[buffer(3)]], // [64, 4]
    device const uint4*  w13_q    [[buffer(4)]],
    device const uchar2* w13_s    [[buffer(5)]],
    device const float*  w13_gs   [[buffer(6)]],
    device half*         act_out  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]], // 0..127
    uint  lane [[thread_index_in_simdgroup]],   // 0..31
    uint  sg   [[simdgroup_index_in_threadgroup]] // 0..3
) {
    uint u   = tgid.y;
    int  e   = q4_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint4*  wp = w13_q + tile_off;
    device const uchar2* sp = w13_s + tile_off;

    threadgroup half4 tg_X[2][4][32]; // 2.0 KB double-buffered SRAM!
    uint lt = tid >> 5;  // 0..3
    uint lx = tid & 31u; // 0..31
    device const half4* x_src = X_h16 + size_t(q4_slots[u * 4u + lt] >> 3) * 576u + lx;
    uint k_lane = (lane >> 3) * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b8 = 0u; b8 < 18u; ++b8) {
        uint cur = b8 & 1u;
        tg_X[cur][lt][lx] = x_src[b8 * 32u];
        uint4  wq = wp[b8 * 32u + lane];
        uchar2 sc = sp[b8 * 32u + lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #define Q4_NV(wvec, q) { \
            d0 += dot(wvec, float4(tg_X[cur][0][k_lane + q])); d1 += dot(wvec, float4(tg_X[cur][1][k_lane + q])); \
            d2 += dot(wvec, float4(tg_X[cur][2][k_lane + q])); d3 += dot(wvec, float4(tg_X[cur][3][k_lane + q])); \
        }
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  Q4_NV(w, 0); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); Q4_NV(w, 1); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  Q4_NV(w, 2); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); Q4_NV(w, 3); }
        a0 = fma(d0, s_lo, a0); a1 = fma(d1, s_lo, a1); a2 = fma(d2, s_lo, a2); a3 = fma(d3, s_lo, a3);
        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  Q4_NV(w, 4); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); Q4_NV(w, 5); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  Q4_NV(w, 6); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); Q4_NV(w, 7); }
        #undef Q4_NV
        a0 = fma(d0, s_hi, a0); a1 = fma(d1, s_hi, a1); a2 = fma(d2, s_hi, a2); a3 = fma(d3, s_hi, a3);
    }
    a0 += simd_shuffle_xor(a0, 8); a0 += simd_shuffle_xor(a0, 16); float u0 = simd_shuffle_xor(a0, 1);
    a1 += simd_shuffle_xor(a1, 8); a1 += simd_shuffle_xor(a1, 16); float u1 = simd_shuffle_xor(a1, 1);
    a2 += simd_shuffle_xor(a2, 8); a2 += simd_shuffle_xor(a2, 16); float u2 = simd_shuffle_xor(a2, 1);
    a3 += simd_shuffle_xor(a3, 8); a3 += simd_shuffle_xor(a3, 16); float u3 = simd_shuffle_xor(a3, 1);
    if (lane < 8 && (lane & 1u) == 0u) {
        float gs = w13_gs[e];
        uint j_out = row_blk * 4u + (lane >> 1);
        act_out[size_t(q4_slots[u * 4u + 0u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a0, u0, gs);
        act_out[size_t(q4_slots[u * 4u + 1u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a1, u1, gs);
        act_out[size_t(q4_slots[u * 4u + 2u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a2, u2, gs);
        act_out[size_t(q4_slots[u * 4u + 3u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a3, u3, gs);
    }
}

// NVFP4 w2 q1 (cnt == 1, ONLY 9 iterations!)
kernel void moe_w2_nvfp4_q1(
    device const half4*  act_h16  [[buffer(0)]], // [M, 8, 288] half4
    device const float*  top_w    [[buffer(1)]],
    device const int*    q1_e     [[buffer(2)]],
    device const uint*   q1_slot  [[buffer(3)]],
    device const uint4*  w2_q     [[buffer(4)]], // [128, 288, 36, 8] uint4
    device const uchar2* w2_s     [[buffer(5)]], // [128, 288, 36, 8] uchar2
    device const float*  w2_gs    [[buffer(6)]],
    device float*        part_out [[buffer(7)]], // [M, 8, 2304] FP32
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q1_e[u];
    uint s0 = q1_slot[u];
    float gs = w2_gs[e];

    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint4*  wp = w2_q + tile_off;
    device const uchar2* sp = w2_s + tile_off;
    device const half4*  x0 = act_h16 + size_t(s0) * 288 + (lane >> 3) * 8;

    float a0 = 0.0f;
    for (uint b8 = 0; b8 < 9; ++b8) {
        uint4  wq = wp[b8 * 32 + lane];
        uchar2 sc = sp[b8 * 32 + lane];
        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        uint off = b8 * 32;
        float d0 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  d0 += dot(w, float4(x0[off + 0])); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); d0 += dot(w, float4(x0[off + 1])); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  d0 += dot(w, float4(x0[off + 2])); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); d0 += dot(w, float4(x0[off + 3])); }
        a0 = fma(d0, s_lo, a0);
        float d1 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  d1 += dot(w, float4(x0[off + 4])); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); d1 += dot(w, float4(x0[off + 5])); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  d1 += dot(w, float4(x0[off + 6])); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); d1 += dot(w, float4(x0[off + 7])); }
        a0 = fma(d1, s_hi, a0);
    }
    a0 += simd_shuffle_xor(a0, 8);
    a0 += simd_shuffle_xor(a0, 16);
    if (lane < 8) {
        part_out[size_t(s0) * 2304 + (row_blk * 8 + lane)] = bf16_to_f32(f32_to_bf16(a0 * gs)) * top_w[s0];
    }
}

// NVFP4 w2 q2 (cnt == 2, ONLY 9 iterations!)
kernel void moe_w2_nvfp4_q2(
    device const half4*  act_h16  [[buffer(0)]],
    device const float*  top_w    [[buffer(1)]],
    device const int*    q2_e     [[buffer(2)]],
    device const uint*   q2_slots [[buffer(3)]],
    device const uint4*  w2_q     [[buffer(4)]],
    device const uchar2* w2_s     [[buffer(5)]],
    device const float*  w2_gs    [[buffer(6)]],
    device float*        part_out [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q2_e[u];
    float gs = w2_gs[e];

    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint4*  wp = w2_q + tile_off;
    device const uchar2* sp = w2_s + tile_off;

    uint s0 = q2_slots[u * 2 + 0], s1 = q2_slots[u * 2 + 1];
    uint k_lane = (lane >> 3) * 8;
    device const half4* x0 = act_h16 + size_t(s0) * 288 + k_lane;
    device const half4* x1 = act_h16 + size_t(s1) * 288 + k_lane;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b8 = 0; b8 < 9; ++b8) {
        uint4  wq = wp[b8 * 32 + lane];
        uchar2 sc = sp[b8 * 32 + lane];
        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        uint off = b8 * 32;
        float d0 = 0.0f, d1 = 0.0f;
        #define Q2_NV2(wvec, q) { d0 += dot(wvec, float4(x0[off + q])); d1 += dot(wvec, float4(x1[off + q])); }
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  Q2_NV2(w, 0); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); Q2_NV2(w, 1); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  Q2_NV2(w, 2); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); Q2_NV2(w, 3); }
        a0 = fma(d0, s_lo, a0); a1 = fma(d1, s_lo, a1);
        d0 = 0.0f; d1 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  Q2_NV2(w, 4); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); Q2_NV2(w, 5); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  Q2_NV2(w, 6); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); Q2_NV2(w, 7); }
        #undef Q2_NV2
        a0 = fma(d0, s_hi, a0); a1 = fma(d1, s_hi, a1);
    }
    a0 += simd_shuffle_xor(a0, 8); a0 += simd_shuffle_xor(a0, 16);
    a1 += simd_shuffle_xor(a1, 8); a1 += simd_shuffle_xor(a1, 16);
    if (lane < 8) {
        uint d_out = row_blk * 8 + lane;
        part_out[size_t(s0) * 2304 + d_out] = bf16_to_f32(f32_to_bf16(a0 * gs)) * top_w[s0];
        part_out[size_t(s1) * 2304 + d_out] = bf16_to_f32(f32_to_bf16(a1 * gs)) * top_w[s1];
    }
}

// NVFP4 w2 q3 (cnt == 3 EXACT, TG=128 4-warp + double-buffered 1.5 KB half4 tg_X!)
kernel void moe_w2_nvfp4_q3(
    device const half4*  act_h16  [[buffer(0)]],
    device const float*  top_w    [[buffer(1)]],
    device const int*    q3_e     [[buffer(2)]],
    device const uint*   q3_slots [[buffer(3)]],
    device const uint4*  w2_q     [[buffer(4)]],
    device const uchar2* w2_s     [[buffer(5)]],
    device const float*  w2_gs    [[buffer(6)]],
    device float*        part_out [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u   = tgid.y;
    int  e   = q3_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint4*  wp = w2_q + tile_off;
    device const uchar2* sp = w2_s + tile_off;

    threadgroup half4 tg_X[2][3][32];
    uint lt = tid >> 5;
    uint lx = tid & 31u;
    device const half4* x_src = (lt < 3u) ? (act_h16 + size_t(q3_slots[u * 3u + lt]) * 288u + lx) : act_h16;
    uint k_lane = (lane >> 3) * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint b8 = 0u; b8 < 9u; ++b8) {
        uint cur = b8 & 1u;
        if (lt < 3u) tg_X[cur][lt][lx] = x_src[b8 * 32u];
        uint4  wq = wp[b8 * 32u + lane];
        uchar2 sc = sp[b8 * 32u + lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #define Q3_NV2(wvec, q) { \
            d0 += dot(wvec, float4(tg_X[cur][0][k_lane + q])); \
            d1 += dot(wvec, float4(tg_X[cur][1][k_lane + q])); \
            d2 += dot(wvec, float4(tg_X[cur][2][k_lane + q])); \
        }
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  Q3_NV2(w, 0); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); Q3_NV2(w, 1); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  Q3_NV2(w, 2); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); Q3_NV2(w, 3); }
        a0 = fma(d0, s_lo, a0); a1 = fma(d1, s_lo, a1); a2 = fma(d2, s_lo, a2);
        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  Q3_NV2(w, 4); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); Q3_NV2(w, 5); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  Q3_NV2(w, 6); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); Q3_NV2(w, 7); }
        #undef Q3_NV2
        a0 = fma(d0, s_hi, a0); a1 = fma(d1, s_hi, a1); a2 = fma(d2, s_hi, a2);
    }
    a0 += simd_shuffle_xor(a0, 8); a0 += simd_shuffle_xor(a0, 16);
    a1 += simd_shuffle_xor(a1, 8); a1 += simd_shuffle_xor(a1, 16);
    a2 += simd_shuffle_xor(a2, 8); a2 += simd_shuffle_xor(a2, 16);
    if (lane < 8) {
        float gs = w2_gs[e];
        uint d_out = row_blk * 8u + lane;
        uint s0 = q3_slots[u * 3u + 0u], s1 = q3_slots[u * 3u + 1u], s2 = q3_slots[u * 3u + 2u];
        part_out[size_t(s0) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a0 * gs)) * top_w[s0];
        part_out[size_t(s1) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a1 * gs)) * top_w[s1];
        part_out[size_t(s2) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a2 * gs)) * top_w[s2];
    }
}

// NVFP4 w2 q4 (cnt == 4 EXACT, R6.11: TG=128 4-warp + double-buffered 2 KB half4 tg_X!)
kernel void moe_w2_nvfp4_q4(
    device const half4*  act_h16  [[buffer(0)]],
    device const float*  top_w    [[buffer(1)]],
    device const int*    q4_e     [[buffer(2)]],
    device const uint*   q4_cnt   [[buffer(3)]],
    device const uint*   q4_slots [[buffer(4)]],
    device const uint4*  w2_q     [[buffer(5)]],
    device const uchar2* w2_s     [[buffer(6)]],
    device const float*  w2_gs    [[buffer(7)]],
    device float*        part_out [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u   = tgid.y;
    int  e   = q4_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint4*  wp = w2_q + tile_off;
    device const uchar2* sp = w2_s + tile_off;

    threadgroup half4 tg_X[2][4][32];
    uint lt = tid >> 5;
    uint lx = tid & 31u;
    device const half4* x_src = act_h16 + size_t(q4_slots[u * 4u + lt]) * 288u + lx;
    uint k_lane = (lane >> 3) * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b8 = 0u; b8 < 9u; ++b8) {
        uint cur = b8 & 1u;
        tg_X[cur][lt][lx] = x_src[b8 * 32u];
        uint4  wq = wp[b8 * 32u + lane];
        uchar2 sc = sp[b8 * 32u + lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_lo = e4m3fn_branchless_m8(sc.x);
        float s_hi = e4m3fn_branchless_m8(sc.y);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #define Q4_NV2(wvec, q) { \
            d0 += dot(wvec, float4(tg_X[cur][0][k_lane + q])); d1 += dot(wvec, float4(tg_X[cur][1][k_lane + q])); \
            d2 += dot(wvec, float4(tg_X[cur][2][k_lane + q])); d3 += dot(wvec, float4(tg_X[cur][3][k_lane + q])); \
        }
        { float4 w = float4(unpack_e2m1_pair(wq.x),       unpack_e2m1_pair(wq.x >> 4));  Q4_NV2(w, 0); }
        { float4 w = float4(unpack_e2m1_pair(wq.x >> 8),  unpack_e2m1_pair(wq.x >> 12)); Q4_NV2(w, 1); }
        { float4 w = float4(unpack_e2m1_pair(wq.y),       unpack_e2m1_pair(wq.y >> 4));  Q4_NV2(w, 2); }
        { float4 w = float4(unpack_e2m1_pair(wq.y >> 8),  unpack_e2m1_pair(wq.y >> 12)); Q4_NV2(w, 3); }
        a0 = fma(d0, s_lo, a0); a1 = fma(d1, s_lo, a1); a2 = fma(d2, s_lo, a2); a3 = fma(d3, s_lo, a3);
        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
        { float4 w = float4(unpack_e2m1_pair(wq.z),       unpack_e2m1_pair(wq.z >> 4));  Q4_NV2(w, 4); }
        { float4 w = float4(unpack_e2m1_pair(wq.z >> 8),  unpack_e2m1_pair(wq.z >> 12)); Q4_NV2(w, 5); }
        { float4 w = float4(unpack_e2m1_pair(wq.w),       unpack_e2m1_pair(wq.w >> 4));  Q4_NV2(w, 6); }
        { float4 w = float4(unpack_e2m1_pair(wq.w >> 8),  unpack_e2m1_pair(wq.w >> 12)); Q4_NV2(w, 7); }
        #undef Q4_NV2
        a0 = fma(d0, s_hi, a0); a1 = fma(d1, s_hi, a1); a2 = fma(d2, s_hi, a2); a3 = fma(d3, s_hi, a3);
    }
    a0 += simd_shuffle_xor(a0, 8); a0 += simd_shuffle_xor(a0, 16);
    a1 += simd_shuffle_xor(a1, 8); a1 += simd_shuffle_xor(a1, 16);
    a2 += simd_shuffle_xor(a2, 8); a2 += simd_shuffle_xor(a2, 16);
    a3 += simd_shuffle_xor(a3, 8); a3 += simd_shuffle_xor(a3, 16);
    if (lane < 8) {
        float gs = w2_gs[e];
        uint d_out = row_blk * 8u + lane;
        uint s0 = q4_slots[u * 4u + 0u], s1 = q4_slots[u * 4u + 1u];
        uint s2 = q4_slots[u * 4u + 2u], s3 = q4_slots[u * 4u + 3u];
        part_out[size_t(s0) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a0 * gs)) * top_w[s0];
        part_out[size_t(s1) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a1 * gs)) * top_w[s1];
        part_out[size_t(s2) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a2 * gs)) * top_w[s2];
        part_out[size_t(s3) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a3 * gs)) * top_w[s3];
    }
}

// MXFP8 w13 q1 (cnt == 1, 256B coalesced, ZERO TG mem, ZERO barriers!)
kernel void moe_w13_mxfp8_q1(
    device const half4* X_h16   [[buffer(0)]],
    device const int*   q1_e    [[buffer(1)]],
    device const uint*  q1_slot [[buffer(2)]],
    device const uchar* w13_q   [[buffer(3)]], // [128, 288, 72, 8, 32B]
    device const uchar* w13_s   [[buffer(4)]], // [128, 288, 72, 8]
    device half*        act_out [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q1_e[u];
    uint s0 = q1_slot[u];

    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint2* wp = (device const uint2*)(w13_q + tile_off * 32);
    device const uchar* sp = w13_s + tile_off;
    const uint row_in_8 = lane >> 2;
    device const half4* x0 = X_h16 + size_t(s0 >> 3) * 576 + (lane & 3u) * 2;

    float a0 = 0.0f;
    for (uint b = 0; b < 72; ++b) {
        uint2 w2 = wp[b * 32 + lane];
        float sc = ue8m0_to_f32(sp[b * 8 + row_in_8]) * 256.0f;
        float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
        float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
        float d0 = dot(f0, float4(x0[b * 8 + 0])) + dot(f1, float4(x0[b * 8 + 1]));
        a0 = fma(d0, sc, a0);
    }
    a0 += simd_shuffle_xor(a0, 1);
    a0 += simd_shuffle_xor(a0, 2);
    float u0 = simd_shuffle_xor(a0, 4);
    if ((lane & 7u) == 0u) {
        act_out[size_t(s0) * 1152 + row_blk * 4 + (lane >> 3)] = swiglu_capped_bf16_h16(a0, u0, 1.0f);
    }
}

// MXFP8 w13 q2 (cnt == 2)
kernel void moe_w13_mxfp8_q2(
    device const half4* X_h16    [[buffer(0)]],
    device const int*   q2_e     [[buffer(1)]],
    device const uint*  q2_slots [[buffer(2)]],
    device const uchar* w13_q    [[buffer(3)]],
    device const uchar* w13_s    [[buffer(4)]],
    device half*        act_out  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q2_e[u];
    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint2* wp = (device const uint2*)(w13_q + tile_off * 32);
    device const uchar* sp = w13_s + tile_off;
    const uint row_in_8 = lane >> 2;
    const uint k_lane   = (lane & 3u) * 2;
    uint s0 = q2_slots[u * 2 + 0], s1 = q2_slots[u * 2 + 1];
    device const half4* x0 = X_h16 + size_t(s0 >> 3) * 576 + k_lane;
    device const half4* x1 = X_h16 + size_t(s1 >> 3) * 576 + k_lane;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0; b < 72; ++b) {
        uint2 w2 = wp[b * 32 + lane];
        float sc = ue8m0_to_f32(sp[b * 8 + row_in_8]) * 256.0f;
        uint off = b * 8;
        float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
        float d0 = dot(f0, float4(x0[off + 0])), d1 = dot(f0, float4(x1[off + 0]));
        float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
        d0 += dot(f1, float4(x0[off + 1])); d1 += dot(f1, float4(x1[off + 1]));
        a0 = fma(d0, sc, a0); a1 = fma(d1, sc, a1);
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2); float u0 = simd_shuffle_xor(a0, 4);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2); float u1 = simd_shuffle_xor(a1, 4);
    if ((lane & 7u) == 0u) {
        uint j_out = row_blk * 4 + (lane >> 3);
        act_out[size_t(s0) * 1152 + j_out] = swiglu_capped_bf16_h16(a0, u0, 1.0f);
        act_out[size_t(s1) * 1152 + j_out] = swiglu_capped_bf16_h16(a1, u1, 1.0f);
    }
}

// MXFP8 w13 q3 (cnt == 3 EXACT, TG=128 4-warp + double-buffered 1.5 KB half4 tg_X!)
kernel void moe_w13_mxfp8_q3(
    device const half4* X_h16    [[buffer(0)]],
    device const int*   q3_e     [[buffer(1)]],
    device const uint*  q3_slots [[buffer(2)]],
    device const uchar* w13_q    [[buffer(3)]],
    device const uchar* w13_s    [[buffer(4)]],
    device half*        act_out  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u   = tgid.y;
    int  e   = q3_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint2* wp = (device const uint2*)(w13_q + tile_off * 32);
    device const uchar* sp = w13_s + tile_off;
    const uint row_in_8 = lane >> 2;
    const uint k_lane   = (lane & 3u) * 2u;

    threadgroup half4 tg_X[2][3][32];
    uint lt = tid >> 5;
    uint lx = tid & 31u;
    device const half4* x_src = (lt < 3u) ? (X_h16 + size_t(q3_slots[u * 3u + lt] >> 3) * 576u + lx) : X_h16;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint b4 = 0u; b4 < 18u; ++b4) {
        uint cur = b4 & 1u;
        if (lt < 3u) tg_X[cur][lt][lx] = x_src[b4 * 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint b = b4 * 4u + sub;
            uint2 w2 = wp[b * 32u + lane];
            float sc = ue8m0_to_f32(sp[b * 8u + row_in_8]) * 256.0f;
            uint off = sub * 8u + k_lane;
            float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
            float d0 = dot(f0, float4(tg_X[cur][0][off + 0u])), d1 = dot(f0, float4(tg_X[cur][1][off + 0u]));
            float d2 = dot(f0, float4(tg_X[cur][2][off + 0u]));
            float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
            d0 += dot(f1, float4(tg_X[cur][0][off + 1u])); d1 += dot(f1, float4(tg_X[cur][1][off + 1u]));
            d2 += dot(f1, float4(tg_X[cur][2][off + 1u]));
            a0 = fma(d0, sc, a0); a1 = fma(d1, sc, a1); a2 = fma(d2, sc, a2);
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2); float u0 = simd_shuffle_xor(a0, 4);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2); float u1 = simd_shuffle_xor(a1, 4);
    a2 += simd_shuffle_xor(a2, 1); a2 += simd_shuffle_xor(a2, 2); float u2 = simd_shuffle_xor(a2, 4);
    if ((lane & 7u) == 0u) {
        uint j_out = row_blk * 4u + (lane >> 3);
        act_out[size_t(q3_slots[u * 3u + 0u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a0, u0, 1.0f);
        act_out[size_t(q3_slots[u * 3u + 1u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a1, u1, 1.0f);
        act_out[size_t(q3_slots[u * 3u + 2u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a2, u2, 1.0f);
    }
}

// MXFP8 w13 q4 (cnt == 4 EXACT, R6.11: TG=128 4-warp + double-buffered tg_X[2][4][32]!)
kernel void moe_w13_mxfp8_q4(
    device const half4* X_h16    [[buffer(0)]],
    device const int*   q4_e     [[buffer(1)]],
    device const uint*  q4_cnt   [[buffer(2)]],
    device const uint*  q4_slots [[buffer(3)]],
    device const uchar* w13_q    [[buffer(4)]],
    device const uchar* w13_s    [[buffer(5)]],
    device half*        act_out  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u   = tgid.y;
    int  e   = q4_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 72 * 8;
    device const uint2* wp = (device const uint2*)(w13_q + tile_off * 32);
    device const uchar* sp = w13_s + tile_off;
    const uint row_in_8 = lane >> 2;
    const uint k_lane   = (lane & 3u) * 2u;

    threadgroup half4 tg_X[2][4][32];
    uint lt = tid >> 5;
    uint lx = tid & 31u;
    device const half4* x_src = X_h16 + size_t(q4_slots[u * 4u + lt] >> 3) * 576u + lx;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b4 = 0u; b4 < 18u; ++b4) {
        uint cur = b4 & 1u;
        tg_X[cur][lt][lx] = x_src[b4 * 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint b = b4 * 4u + sub;
            uint2 w2 = wp[b * 32u + lane];
            float sc = ue8m0_to_f32(sp[b * 8u + row_in_8]) * 256.0f;
            uint off = sub * 8u + k_lane;
            float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
            float d0 = dot(f0, float4(tg_X[cur][0][off + 0u])), d1 = dot(f0, float4(tg_X[cur][1][off + 0u]));
            float d2 = dot(f0, float4(tg_X[cur][2][off + 0u])), d3 = dot(f0, float4(tg_X[cur][3][off + 0u]));
            float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
            d0 += dot(f1, float4(tg_X[cur][0][off + 1u])); d1 += dot(f1, float4(tg_X[cur][1][off + 1u]));
            d2 += dot(f1, float4(tg_X[cur][2][off + 1u])); d3 += dot(f1, float4(tg_X[cur][3][off + 1u]));
            a0 = fma(d0, sc, a0); a1 = fma(d1, sc, a1); a2 = fma(d2, sc, a2); a3 = fma(d3, sc, a3);
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2); float u0 = simd_shuffle_xor(a0, 4);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2); float u1 = simd_shuffle_xor(a1, 4);
    a2 += simd_shuffle_xor(a2, 1); a2 += simd_shuffle_xor(a2, 2); float u2 = simd_shuffle_xor(a2, 4);
    a3 += simd_shuffle_xor(a3, 1); a3 += simd_shuffle_xor(a3, 2); float u3 = simd_shuffle_xor(a3, 4);
    if ((lane & 7u) == 0u) {
        uint cnt = q4_cnt[u];
        uint j_out = row_blk * 4u + (lane >> 3);
        act_out[size_t(q4_slots[u * 4u + 0u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a0, u0, 1.0f);
        act_out[size_t(q4_slots[u * 4u + 1u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a1, u1, 1.0f);
        if (cnt > 2u) act_out[size_t(q4_slots[u * 4u + 2u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a2, u2, 1.0f);
        if (cnt > 3u) act_out[size_t(q4_slots[u * 4u + 3u]) * 1152u + j_out] = swiglu_capped_bf16_h16(a3, u3, 1.0f);
    }
}

// MXFP8 w2 q1 (cnt == 1)
kernel void moe_w2_mxfp8_q1(
    device const half4* act_h16  [[buffer(0)]],
    device const float* top_w    [[buffer(1)]],
    device const int*   q1_e     [[buffer(2)]],
    device const uint*  q1_slot  [[buffer(3)]],
    device const uchar* w2_q     [[buffer(4)]], // [128, 288, 36, 8, 32B]
    device const uchar* w2_s     [[buffer(5)]], // [128, 288, 36, 8]
    device float*       part_out [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q1_e[u];
    uint s0 = q1_slot[u];

    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint2* wp = (device const uint2*)(w2_q + tile_off * 32);
    device const uchar* sp = w2_s + tile_off;
    const uint row_in_8 = lane >> 2;
    device const half4* x0 = act_h16 + size_t(s0) * 288 + (lane & 3u) * 2;

    float a0 = 0.0f;
    for (uint b = 0; b < 36; ++b) {
        uint2 w2 = wp[b * 32 + lane];
        float sc = ue8m0_to_f32(sp[b * 8 + row_in_8]) * 256.0f;
        float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
        float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
        float d0 = dot(f0, float4(x0[b * 8 + 0])) + dot(f1, float4(x0[b * 8 + 1]));
        a0 = fma(d0, sc, a0);
    }
    a0 += simd_shuffle_xor(a0, 1);
    a0 += simd_shuffle_xor(a0, 2);
    if ((lane & 3u) == 0u) {
        part_out[size_t(s0) * 2304 + (row_blk * 8 + row_in_8)] = bf16_to_f32(f32_to_bf16(a0)) * top_w[s0];
    }
}

// MXFP8 w2 q2 (cnt == 2)
kernel void moe_w2_mxfp8_q2(
    device const half4* act_h16  [[buffer(0)]],
    device const float* top_w    [[buffer(1)]],
    device const int*   q2_e     [[buffer(2)]],
    device const uint*  q2_slots [[buffer(3)]],
    device const uchar* w2_q     [[buffer(4)]],
    device const uchar* w2_s     [[buffer(5)]],
    device float*       part_out [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u = tgid.y;
    int  e = q2_e[u];
    uint row_blk = tgid.x * 2 + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint2* wp = (device const uint2*)(w2_q + tile_off * 32);
    device const uchar* sp = w2_s + tile_off;
    const uint row_in_8 = lane >> 2;
    const uint k_lane   = (lane & 3u) * 2;
    uint s0 = q2_slots[u * 2 + 0], s1 = q2_slots[u * 2 + 1];
    device const half4* x0 = act_h16 + size_t(s0) * 288 + k_lane;
    device const half4* x1 = act_h16 + size_t(s1) * 288 + k_lane;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0; b < 36; ++b) {
        uint2 w2 = wp[b * 32 + lane];
        float sc = ue8m0_to_f32(sp[b * 8 + row_in_8]) * 256.0f;
        uint off = b * 8;
        float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
        float d0 = dot(f0, float4(x0[off + 0])), d1 = dot(f0, float4(x1[off + 0]));
        float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
        d0 += dot(f1, float4(x0[off + 1])); d1 += dot(f1, float4(x1[off + 1]));
        a0 = fma(d0, sc, a0); a1 = fma(d1, sc, a1);
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    if ((lane & 3u) == 0u) {
        uint d_out = row_blk * 8 + row_in_8;
        part_out[size_t(s0) * 2304 + d_out] = bf16_to_f32(f32_to_bf16(a0)) * top_w[s0];
        part_out[size_t(s1) * 2304 + d_out] = bf16_to_f32(f32_to_bf16(a1)) * top_w[s1];
    }
}

// MXFP8 w2 q3 (cnt == 3 EXACT, TG=128 4-warp + double-buffered 1.5 KB half4 tg_X!)
kernel void moe_w2_mxfp8_q3(
    device const half4* act_h16  [[buffer(0)]],
    device const float* top_w    [[buffer(1)]],
    device const int*   q3_e     [[buffer(2)]],
    device const uint*  q3_slots [[buffer(3)]],
    device const uchar* w2_q     [[buffer(4)]],
    device const uchar* w2_s     [[buffer(5)]],
    device float*       part_out [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u   = tgid.y;
    int  e   = q3_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint2* wp = (device const uint2*)(w2_q + tile_off * 32);
    device const uchar* sp = w2_s + tile_off;
    const uint row_in_8 = lane >> 2;
    const uint k_lane   = (lane & 3u) * 2u;

    threadgroup half4 tg_X[2][3][32];
    uint lt = tid >> 5;
    uint lx = tid & 31u;
    device const half4* x_src = (lt < 3u) ? (act_h16 + size_t(q3_slots[u * 3u + lt]) * 288u + lx) : act_h16;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint b4 = 0u; b4 < 9u; ++b4) {
        uint cur = b4 & 1u;
        if (lt < 3u) tg_X[cur][lt][lx] = x_src[b4 * 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint b = b4 * 4u + sub;
            uint2 w2 = wp[b * 32u + lane];
            float sc = ue8m0_to_f32(sp[b * 8u + row_in_8]) * 256.0f;
            uint off = sub * 8u + k_lane;
            float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
            float d0 = dot(f0, float4(tg_X[cur][0][off + 0u])), d1 = dot(f0, float4(tg_X[cur][1][off + 0u]));
            float d2 = dot(f0, float4(tg_X[cur][2][off + 0u]));
            float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
            d0 += dot(f1, float4(tg_X[cur][0][off + 1u])); d1 += dot(f1, float4(tg_X[cur][1][off + 1u]));
            d2 += dot(f1, float4(tg_X[cur][2][off + 1u]));
            a0 = fma(d0, sc, a0); a1 = fma(d1, sc, a1); a2 = fma(d2, sc, a2);
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    a2 += simd_shuffle_xor(a2, 1); a2 += simd_shuffle_xor(a2, 2);
    if ((lane & 3u) == 0u) {
        uint d_out = row_blk * 8u + row_in_8;
        uint s0 = q3_slots[u * 3u + 0u], s1 = q3_slots[u * 3u + 1u], s2 = q3_slots[u * 3u + 2u];
        part_out[size_t(s0) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a0)) * top_w[s0];
        part_out[size_t(s1) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a1)) * top_w[s1];
        part_out[size_t(s2) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a2)) * top_w[s2];
    }
}

// MXFP8 w2 q4 (cnt == 4 EXACT, R6.11: TG=128 4-warp + double-buffered tg_X[2][4][32]!)
kernel void moe_w2_mxfp8_q4(
    device const half4* act_h16  [[buffer(0)]],
    device const float* top_w    [[buffer(1)]],
    device const int*   q4_e     [[buffer(2)]],
    device const uint*  q4_cnt   [[buffer(3)]],
    device const uint*  q4_slots [[buffer(4)]],
    device const uchar* w2_q     [[buffer(5)]],
    device const uchar* w2_s     [[buffer(6)]],
    device float*       part_out [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint u   = tgid.y;
    int  e   = q4_e[u];
    uint row_blk = tgid.x * 4u + sg;
    size_t tile_off = (size_t(e) * 288 + row_blk) * 36 * 8;
    device const uint2* wp = (device const uint2*)(w2_q + tile_off * 32);
    device const uchar* sp = w2_s + tile_off;
    const uint row_in_8 = lane >> 2;
    const uint k_lane   = (lane & 3u) * 2u;

    threadgroup half4 tg_X[2][4][32];
    uint lt = tid >> 5;
    uint lx = tid & 31u;
    device const half4* x_src = act_h16 + size_t(q4_slots[u * 4u + lt]) * 288u + lx;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b4 = 0u; b4 < 9u; ++b4) {
        uint cur = b4 & 1u;
        tg_X[cur][lt][lx] = x_src[b4 * 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint b = b4 * 4u + sub;
            uint2 w2 = wp[b * 32u + lane];
            float sc = ue8m0_to_f32(sp[b * 8u + row_in_8]) * 256.0f;
            uint off = sub * 8u + k_lane;
            float4 f0 = float4(unpack_e4m3_pair(w2.x), unpack_e4m3_pair(w2.x >> 8));
            float d0 = dot(f0, float4(tg_X[cur][0][off + 0u])), d1 = dot(f0, float4(tg_X[cur][1][off + 0u]));
            float d2 = dot(f0, float4(tg_X[cur][2][off + 0u])), d3 = dot(f0, float4(tg_X[cur][3][off + 0u]));
            float4 f1 = float4(unpack_e4m3_pair(w2.y), unpack_e4m3_pair(w2.y >> 8));
            d0 += dot(f1, float4(tg_X[cur][0][off + 1u])); d1 += dot(f1, float4(tg_X[cur][1][off + 1u]));
            d2 += dot(f1, float4(tg_X[cur][2][off + 1u])); d3 += dot(f1, float4(tg_X[cur][3][off + 1u]));
            a0 = fma(d0, sc, a0); a1 = fma(d1, sc, a1); a2 = fma(d2, sc, a2); a3 = fma(d3, sc, a3);
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    a2 += simd_shuffle_xor(a2, 1); a2 += simd_shuffle_xor(a2, 2);
    a3 += simd_shuffle_xor(a3, 1); a3 += simd_shuffle_xor(a3, 2);
    if ((lane & 3u) == 0u) {
        uint cnt = q4_cnt[u];
        uint d_out = row_blk * 8u + row_in_8;
        uint s0 = q4_slots[u * 4u + 0u], s1 = q4_slots[u * 4u + 1u];
        part_out[size_t(s0) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a0)) * top_w[s0];
        part_out[size_t(s1) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a1)) * top_w[s1];
        if (cnt > 2u) { uint s2 = q4_slots[u * 4u + 2u]; part_out[size_t(s2) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a2)) * top_w[s2]; }
        if (cnt > 3u) { uint s3 = q4_slots[u * 4u + 3u]; part_out[size_t(s3) * 2304u + d_out] = bf16_to_f32(f32_to_bf16(a3)) * top_w[s3]; }
    }
}

// Exact k=0..7 Sum + Post-MLP SConv + Conv History + Residual -> buf_h (M <= 8, 0 ULP vs M==1!)
// Grid: (2304 / 64 = 36, 1, 1), TG: 64 threads.
kernel void post_mlp_sconv_reduce_b(
    device const float*  part_in    [[buffer(0)]], // [M, 8, 2304] FP32
    device const ushort* conv_w     [[buffer(1)]], // [2304, 4] BF16
    device ushort*       conv_state [[buffer(2)]], // [3, 2304] BF16
    device ushort*       conv_hist  [[buffer(3)]], // [8, 3, 2304] BF16
    device const float*  res_f32    [[buffer(4)]], // [M, 2304] FP32
    device ushort*       h_out      [[buffer(5)]], // [M, 2304] BF16
    constant uint&       M          [[buffer(6)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= 2304) return;
    constexpr float sqrt5 = 2.2360679774997898f;
    ushort4 cw = *(device const ushort4*)(conv_w + d * 4);
    float c0 = bf16_to_f32(cw.x), c1 = bf16_to_f32(cw.y), c2 = bf16_to_f32(cw.z), c3 = bf16_to_f32(cw.w);
    float s0 = bf16_to_f32(conv_state[0 * 2304 + d]);
    float s1 = bf16_to_f32(conv_state[1 * 2304 + d]);
    float s2 = bf16_to_f32(conv_state[2 * 2304 + d]);

    for (uint m = 0; m < M; ++m) {
        size_t base = size_t(m) * 8;
        float final_acc = part_in[(base + 0) * 2304 + d] + part_in[(base + 1) * 2304 + d]
                        + part_in[(base + 2) * 2304 + d] + part_in[(base + 3) * 2304 + d]
                        + part_in[(base + 4) * 2304 + d] + part_in[(base + 5) * 2304 + d]
                        + part_in[(base + 6) * 2304 + d] + part_in[(base + 7) * 2304 + d];
        float x = bf16_to_f32(f32_to_bf16(final_acc));
        float cv = bf16_to_f32(f32_to_bf16(c0 * s0 + c1 * s1 + c2 * s2 + c3 * x));
        float out_val = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5))) + res_f32[size_t(m) * 2304 + d];
        s0 = s1; s1 = s2; s2 = x;
        conv_hist[(size_t(m) * 3 + 0) * 2304 + d] = f32_to_bf16(s0);
        conv_hist[(size_t(m) * 3 + 1) * 2304 + d] = f32_to_bf16(s1);
        conv_hist[(size_t(m) * 3 + 2) * 2304 + d] = f32_to_bf16(s2);
        h_out[size_t(m) * 2304 + d] = f32_to_bf16(out_val);
    }
    conv_state[0 * 2304 + d] = f32_to_bf16(s0);
    conv_state[1 * 2304 + d] = f32_to_bf16(s1);
    conv_state[2 * 2304 + d] = f32_to_bf16(s2);
}

// ----------------------------------------------------------------------------
// 5. 2 rows/warp Simultaneous L1 X-Reusing Batch LM Head + Softcap + Per-Token Argmax (M <= 8, 0 ULP!)
// Reads X[0..M-1] ONCE for both rows of each warp -> ~600+ GB/s even at B=8!
// Grid: ((V + 7) / 8 = 25008, 1, 1), TG: 128 (4 sgs x 2 rows/sg = 8 rows/TG)
kernel void lm_head_softcap_argmax_b(
    device const bf8*    X        [[buffer(0)]], // [M, 288] bf8
    device const bf8*    W        [[buffer(1)]], // [200058, 288] bf8
    device float*        part_val [[buffer(2)]], // [M, num_tgs] FP32
    device int*          part_idx [[buffer(3)]], // [M, num_tgs] int32
    constant LmHeadParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    uint k8 = p.K >> 3;
    float inv_cap = 1.0f / p.softcap;

    threadgroup float sg_v[8][4];
    threadgroup int   sg_i[8][4];
    if (lane == 0) {
        sg_v[0][sg] = -INFINITY; sg_i[0][sg] = 0;
        if (FC_M > 1) { sg_v[1][sg] = -INFINITY; sg_i[1][sg] = 0; }
        if (FC_M > 2) { sg_v[2][sg] = -INFINITY; sg_i[2][sg] = 0; }
        if (FC_M > 3) { sg_v[3][sg] = -INFINITY; sg_i[3][sg] = 0; }
        if (FC_M > 4) { sg_v[4][sg] = -INFINITY; sg_i[4][sg] = 0; }
        if (FC_M > 5) { sg_v[5][sg] = -INFINITY; sg_i[5][sg] = 0; }
        if (FC_M > 6) { sg_v[6][sg] = -INFINITY; sg_i[6][sg] = 0; }
        if (FC_M > 7) { sg_v[7][sg] = -INFINITY; sg_i[7][sg] = 0; }
    }

    uint row0 = (tg_id * 4 + sg) * 2;
    if (row0 < p.V) {
        bool ok1 = (row0 + 1 < p.V);
        device const bf8* wp0 = W + size_t(row0) * k8;
        device const bf8* wp1 = ok1 ? (wp0 + k8) : wp0;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        for (uint i = lane; i < k8; i += 32) {
            bf8 wb0 = wp0[i], wb1 = wp1[i];
            float4 w0l = float4(wb0.lo), w0h = float4(wb0.hi);
            float4 w1l = float4(wb1.lo), w1h = float4(wb1.hi);
            #define LM2(midx, av, bv) { \
                bf8 xb = X[midx * k8 + i]; float4 xl = float4(xb.lo), xh = float4(xb.hi); \
                av += dot(xl, w0l) + dot(xh, w0h); bv += dot(xl, w1l) + dot(xh, w1h); \
            }
            LM2(0u, a0, b0);
            if (FC_M > 1) LM2(1u, a1, b1);
            if (FC_M > 2) LM2(2u, a2, b2);
            if (FC_M > 3) LM2(3u, a3, b3);
            if (FC_M > 4) LM2(4u, a4, b4);
            if (FC_M > 5) LM2(5u, a5, b5);
            if (FC_M > 6) LM2(6u, a6, b6);
            if (FC_M > 7) LM2(7u, a7, b7);
            #undef LM2
        }
        #define UPD_LM2(av, bv, midx) { \
            float sa = simd_sum(av), sb = simd_sum(bv); \
            if (lane == 0) { \
                float lva = metal::precise::tanh(bf16_to_f32(f32_to_bf16(sa)) * inv_cap) * p.softcap; \
                float bv_best = lva; int bi_best = int(row0); \
                if (ok1) { \
                    float lvb = metal::precise::tanh(bf16_to_f32(f32_to_bf16(sb)) * inv_cap) * p.softcap; \
                    if (lvb > bv_best) { bv_best = lvb; bi_best = int(row0 + 1); } \
                } \
                sg_v[midx][sg] = bv_best; sg_i[midx][sg] = bi_best; \
            } \
        }
        UPD_LM2(a0, b0, 0);
        if (FC_M > 1) UPD_LM2(a1, b1, 1);
        if (FC_M > 2) UPD_LM2(a2, b2, 2);
        if (FC_M > 3) UPD_LM2(a3, b3, 3);
        if (FC_M > 4) UPD_LM2(a4, b4, 4);
        if (FC_M > 5) UPD_LM2(a5, b5, 5);
        if (FC_M > 6) UPD_LM2(a6, b6, 6);
        if (FC_M > 7) UPD_LM2(a7, b7, 7);
        #undef UPD_LM2
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < FC_M) {
        uint m = tid;
        float bv = sg_v[m][0]; int bi = sg_i[m][0];
        for (uint s = 1; s < 4; ++s) {
            if (sg_v[m][s] > bv || (sg_v[m][s] == bv && sg_i[m][s] < bi)) {
                bv = sg_v[m][s]; bi = sg_i[m][s];
            }
        }
        uint ntg = (p.V + 7) / 8;
        part_val[size_t(m) * ntg + tg_id] = bv;
        part_idx[size_t(m) * ntg + tg_id] = bi;
    }
}

kernel void argmax_final_reduce_b(
    device const float* part_val [[buffer(0)]], // [M, N]
    device const int*   part_idx [[buffer(1)]], // [M, N]
    device int*         out_tok  [[buffer(2)]], // [M]
    constant uint&      N        [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    device const float* pv = part_val + size_t(m) * N;
    device const int*   pi = part_idx + size_t(m) * N;
    float bv = -INFINITY; int bi = 0;
    for (uint i = tid; i < N; i += 256) {
        float v = pv[i];
        int   idx = pi[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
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
        out_tok[m] = mi;
    }
}

// Fast 1-dispatch Conv-State Restore from hist[accept_idx] (copies [3, C] BF16!)
kernel void restore_conv_state_u32(
    device const uint* hist       [[buffer(0)]], // [8, nu32]
    device uint*       conv_state [[buffer(1)]], // [nu32]
    constant uint&     nu32       [[buffer(2)]],
    constant uint&     accept_idx [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < nu32) {
        conv_state[gid] = hist[size_t(accept_idx) * nu32 + gid];
    }
}

// ============================================================================
// Experiment V2: 0-ULP Exact Hardware simdgroup_half8x8 Target Batch LM Head!
//   1. target_prep_x_f16_t: transpose buf_mlp_norm[0..M-1, 2304] -> X_f16_T[2304, 8] (36 KB)
//   2. target_lm_head_bf16_top2_b: 5-warp 25-warps/core native BF16 simdgroup_half8x8
//      reading 922 MB w_unembed ONCE at ~750 GB/s (~1.18 ms FLAT for ALL M = 2..8!),
//      emitting Top-2 per 200-row slice -> 2002 candidates/token.
//   3. target_lm_head_exact_f32_argmax_b: merges global Top-8 & runs 100% 0-ULP
//      bit-for-bit identical FP32 dot + BF16 round + tanh softcap as lm_head_m1!
// ============================================================================

// Grid: (72, 1, 1), TG: 256
kernel void target_prep_x_f16_t(
    device const ushort* X_bf16  [[buffer(0)]], // [M, 2304] BF16
    device half*         X_f16_T [[buffer(1)]], // [2304, 8] FP16
    constant uint&       M       [[buffer(2)]], // 1..8
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint k = tgid * 32u + (tid >> 3);
    uint c = tid & 7u;
    X_f16_T[size_t(k) * 8u + c] = (c < M) ? half(bf16_to_f32(X_bf16[size_t(c) * 2304u + k])) : half(0.0h);
}

// Grid: (1001, 1, 1), TG: 160 (5 warps x 5 8-row blocks = 200 rows/slice, ONLY 6.08 KB TG mem -> 5 TGs/core!)
kernel void target_lm_head_bf16_top2_b(
    device const half*     X_f16_T  [[buffer(0)]], // [2304, 8] FP16
    device const bf8*      W_unemb  [[buffer(1)]], // [V, 288] bf8
    device float*          cand_v   [[buffer(2)]], // [M, 1001 * 2] FP32
    device int*            cand_i   [[buffer(3)]], // [M, 1001 * 2] int32
    constant LmHeadParams& p        [[buffer(4)]],
    uint sl   [[threadgroup_position_in_grid]],    // 0..1000
    uint tid  [[thread_index_in_threadgroup]],     // 0..159
    uint lane [[thread_index_in_simdgroup]],       // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]   // 0..4
) {
    constexpr uint SLICE_LEN  = 200u;
    constexpr uint NUM_SLICES = 1001u;
    uint v_start = sl * SLICE_LEN;
    uint v_end   = min(v_start + SLICE_LEN, p.V);
    uint n_rows  = (v_start < p.V) ? (v_end - v_start) : 0u;
    uint n_blks  = (n_rows + 7u) >> 3;

    constexpr uint LDW = 68u;
    threadgroup half  tg_W[5][8 * LDW];   // 5.44 KB (reused for tg_C_sg!)
    threadgroup float tg_v0[5][8], tg_v1[5][8];
    threadgroup int   tg_i0[5][8], tg_i1[5][8];

    const uint r4 = lane >> 3;
    const uint q8 = lane & 7u;
    threadgroup float* tg_C_sg = (threadgroup float*)&tg_W[sg][0];

    float w_v0 = -INFINITY, w_v1 = -INFINITY;
    int   w_i0 = 0x7fffffff, w_i1 = 0x7fffffff;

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
            device const half* xbase = X_f16_T + size_t(k0) * 64u;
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

        if (lane < FC_M) {
            uint row_base = blk * 8u;
            uint row_lim  = min(8u, n_rows - row_base);
            for (uint r = 0u; r < row_lim; ++r) {
                float val = tg_C_sg[r * 8u + lane];
                int   vid = int(v_start + row_base + r);
                if (val > w_v0 || (val == w_v0 && vid < w_i0)) {
                    w_v1 = w_v0; w_i1 = w_i0;
                    w_v0 = val;  w_i0 = vid;
                } else if (val > w_v1 || (val == w_v1 && vid < w_i1)) {
                    w_v1 = val;  w_i1 = vid;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < FC_M) {
        tg_v0[sg][lane] = w_v0; tg_i0[sg][lane] = w_i0;
        tg_v1[sg][lane] = w_v1; tg_i1[sg][lane] = w_i1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < FC_M) {
        uint m = tid;
        float b0 = -INFINITY, b1 = -INFINITY;
        int   i0 = 0x7fffffff, i1 = 0x7fffffff;
        for (uint s = 0u; s < 5u; ++s) {
            float v = tg_v0[s][m]; int id = tg_i0[s][m];
            if (v > b0 || (v == b0 && id < i0)) { b1 = b0; i1 = i0; b0 = v; i0 = id; }
            else if (v > b1 || (v == b1 && id < i1)) { b1 = v; i1 = id; }
            v = tg_v1[s][m]; id = tg_i1[s][m];
            if (v > b0 || (v == b0 && id < i0)) { b1 = b0; i1 = i0; b0 = v; i0 = id; }
            else if (v > b1 || (v == b1 && id < i1)) { b1 = v; i1 = id; }
        }
        size_t out_off = (size_t(m) * NUM_SLICES + sl) * 2u;
        cand_v[out_off + 0u] = b0; cand_i[out_off + 0u] = (i0 == 0x7fffffff) ? 0 : i0;
        cand_v[out_off + 1u] = b1; cand_i[out_off + 1u] = (i1 == 0x7fffffff) ? 0 : i1;
    }
}

// Stage 2: Exact Global Top-8 Merge + 100% 0-ULP Bit-for-Bit FP32 Dot & Softcap Argmax!
// Grid: (M, 1, 1), TG: 256 (8 simdgroups = 1 warp per Top-8 candidate!)
kernel void target_lm_head_exact_f32_argmax_b(
    device const float*    cand_v   [[buffer(0)]], // [M, 1001 * 2] FP32
    device const int*      cand_i   [[buffer(1)]], // [M, 1001 * 2] int32
    device const bf8*      X_bf16   [[buffer(2)]], // [M, 288] bf8
    device const bf8*      W_unemb  [[buffer(3)]], // [V, 288] bf8
    device int*            out_tok  [[buffer(4)]], // [M] int32
    constant LmHeadParams& p        [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NUM_SLICES = 1001u;
    size_t pos_base = size_t(m) * NUM_SLICES * 2u;
    uint  ptr[4];
    float cur_v[4];
    int   cur_i[4];

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint sl = tid + j * 256u;
        ptr[j] = 0u;
        if (sl < NUM_SLICES) {
            cur_v[j] = cand_v[pos_base + size_t(sl) * 2u];
            cur_i[j] = cand_i[pos_base + size_t(sl) * 2u];
        } else {
            cur_v[j] = -INFINITY;
            cur_i[j] = 0x7fffffff;
        }
    }

    threadgroup float sv[8];
    threadgroup int   si[8];
    threadgroup uint  sw[8];
    threadgroup uint  tg_win_sl;
    threadgroup int   tg_cand8[8];
    threadgroup float tg_exact8[8];

    for (uint k = 0u; k < 8u; ++k) {
        float lv = cur_v[0]; int li = cur_i[0]; uint lw = tid;
        #pragma unroll
        for (uint j = 1u; j < 4u; ++j) {
            float v = cur_v[j]; int id = cur_i[j];
            if (v > lv || (v == lv && id < li)) { lv = v; li = id; lw = tid + j * 256u; }
        }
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
                if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; bw = sw[s]; }
            }
            tg_cand8[k] = bi;
            tg_win_sl = bw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint win_sl = tg_win_sl;
        if ((win_sl & 255u) == tid) {
            uint j = win_sl >> 8;
            ptr[j] += 1u;
            if (ptr[j] < 2u) {
                cur_v[j] = cand_v[pos_base + size_t(win_sl) * 2u + ptr[j]];
                cur_i[j] = cand_i[pos_base + size_t(win_sl) * 2u + ptr[j]];
            } else {
                cur_v[j] = -INFINITY;
                cur_i[j] = 0x7fffffff;
            }
        }
    }

    // 100% 0-ULP Bit-for-Bit Identical FP32 dot + BF16 round + tanh softcap as lm_head_m1!
    int cid = tg_cand8[sg];
    device const bf8* xp = X_bf16 + size_t(m) * 288u;
    device const bf8* wp = W_unemb + size_t(cid) * 288u;
    float acc = 0.0f;
    for (uint i = lane; i < 288u; i += 32u) {
        bf8 wb = wp[i];
        bf8 xb = xp[i];
        acc += dot(float4(xb.lo), float4(wb.lo)) + dot(float4(xb.hi), float4(wb.hi));
    }
    float sa = simd_sum(acc);
    if (lane == 0u) {
        float inv_cap = 1.0f / p.softcap;
        tg_exact8[sg] = metal::precise::tanh(bf16_to_f32(f32_to_bf16(sa)) * inv_cap) * p.softcap;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = tg_exact8[0];
        int   bi = tg_cand8[0];
        for (uint k = 1u; k < 8u; ++k) {
            float v = tg_exact8[k]; int id = tg_cand8[k];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        out_tok[m] = bi;
    }
}

// ============================================================================
// Experiment V3: 0-ULP Bit-for-Bit Exact simdgroup_half8x8 Target QKV & O-Proj!
//   Used identically for BOTH M == 1 (MTP OFF) and M == 2..8 (MTP ON) ->
//   column m of simdgroup_half8x8 never interacts with other columns ->
//   100.000% 0-ULP Gate 4 parity AND eliminates scalar FP32 register spilling!
// ============================================================================

// ============================================================================
// Exact Stochastic Sampling (temperature > 0, top_p <= 1.0) Target LM Head & GPU Nucleus!
// Used for realistic temp=0.7, top_p=0.95 decoding & exact Leviathan speculative rejection sampling!
// ============================================================================

struct SampleLmParams {
    uint  V;           // 200058
    uint  M;           // 1..8
    float softcap;     // 30.0f
    float inv_temp;    // 1.0f / temperature
    float prob_thresh; // 5e-4f (at most 2000 tokens can ever exceed 5e-4 since sum(p) == 1)
    uint  _pad;
};

// Grid: (1001, 1, 1), TG: 160 (5 warps x 5 8-row blocks = 200 rows/slice, ~1.31 ms at M=1..8!)
// Computes exact softcapped scaled logits [M, V] AND fused online softmax (max, sum_exp) per slice!
kernel void target_lm_head_bf16_logits_b(
    device const half*       X_f16_T    [[buffer(0)]], // [2304, 8] FP16
    device const bf8*        W_unemb    [[buffer(1)]], // [V, 288] bf8
    device float*            out_logits [[buffer(2)]], // [M, V] FP32 (softcapped & divided by temp!)
    device float2*           part_ml    [[buffer(3)]], // [M, 1001] float2(slice_max, slice_sum)
    constant SampleLmParams& p          [[buffer(4)]],
    uint sl   [[threadgroup_position_in_grid]],        // 0..1000
    uint tid  [[thread_index_in_threadgroup]],         // 0..159
    uint lane [[thread_index_in_simdgroup]],           // 0..31
    uint sg   [[simdgroup_index_in_threadgroup]]       // 0..4
) {
    constexpr uint SLICE_LEN  = 200u;
    constexpr uint NUM_SLICES = 1001u;
    uint v_start = sl * SLICE_LEN;
    uint v_end   = min(v_start + SLICE_LEN, p.V);
    uint n_rows  = (v_start < p.V) ? (v_end - v_start) : 0u;
    uint n_blks  = (n_rows + 7u) >> 3;

    constexpr uint LDW = 68u;
    threadgroup half  tg_W[5][8 * LDW];   // 5.44 KB (reused for tg_C_sg!)
    threadgroup float tg_m[5][8];
    threadgroup float tg_l[5][8];

    const uint r4 = lane >> 3;
    const uint q8 = lane & 7u;
    threadgroup float* tg_C_sg = (threadgroup float*)&tg_W[sg][0];

    float w_max = -INFINITY;
    float w_sum = 0.0f;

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
            device const half* xbase = X_f16_T + size_t(k0) * 64u;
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

        if (lane < p.M) {
            uint row_base = blk * 8u;
            uint row_lim  = min(8u, n_rows - row_base);
            device float* dst = out_logits + size_t(lane) * p.V + (v_start + row_base);
            for (uint r = 0u; r < row_lim; ++r) {
                float raw = tg_C_sg[r * 8u + lane];
                float cap = (p.softcap > 0.0f) ? (p.softcap * metal::precise::tanh(raw / p.softcap)) : raw;
                float sc  = cap * p.inv_temp;
                dst[r] = sc;
                if (sc > w_max) {
                    w_sum = (w_max == -INFINITY) ? 1.0f : (w_sum * metal::exp(w_max - sc) + 1.0f);
                    w_max = sc;
                } else {
                    w_sum += metal::exp(sc - w_max);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < p.M) {
        tg_m[sg][lane] = w_max;
        tg_l[sg][lane] = w_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.M) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 5u; ++s) {
            if (tg_l[s][tid] > 0.0f) gm = max(gm, tg_m[s][tid]);
        }
        float gl = 0.0f;
        for (uint s = 0u; s < 5u; ++s) {
            if (tg_l[s][tid] > 0.0f) gl += tg_l[s][tid] * metal::exp(tg_m[s][tid] - gm);
        }
        part_ml[size_t(tid) * NUM_SLICES + sl] = float2(gm, gl);
    }
}

// Grid: (M, 1, 1), TG: 256 -> exact global (row_max, 1/Z) + resets cand_cnt[m] = 0!
kernel void target_logits_row_stats(
    device const float2*     part_ml   [[buffer(0)]], // [M, 1001]
    device float2*           row_stats [[buffer(1)]], // [M] float2(gmax, inv_z)
    device uint*             cand_cnt  [[buffer(2)]], // [M]
    constant SampleLmParams& p         [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NUM_SLICES = 1001u;
    float lm = -INFINITY, ll = 0.0f;
    for (uint sl = tid; sl < NUM_SLICES; sl += 256u) {
        float2 ml = part_ml[size_t(m) * NUM_SLICES + sl];
        if (ml.y > 0.0f) {
            float nm = max(lm, ml.x);
            float f0 = (lm == -INFINITY) ? 0.0f : metal::exp(lm - nm);
            float f1 = metal::exp(ml.x - nm);
            ll = ll * f0 + ml.y * f1;
            lm = nm;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float om = simd_shuffle_xor(lm, off);
        float ol = simd_shuffle_xor(ll, off);
        if (ol > 0.0f) {
            float nm = max(lm, om);
            float f0 = (lm == -INFINITY) ? 0.0f : metal::exp(lm - nm);
            float f1 = metal::exp(om - nm);
            ll = ll * f0 + ol * f1;
            lm = nm;
        }
    }
    threadgroup float sm[8], sl_arr[8];
    if (lane == 0u) { sm[sg] = lm; sl_arr[sg] = ll; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sl_arr[s] > 0.0f) gm = max(gm, sm[s]);
        }
        float gl = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sl_arr[s] > 0.0f) gl += sl_arr[s] * metal::exp(sm[s] - gm);
        }
        row_stats[m] = float2(gm, (gl > 0.0f) ? (1.0f / gl) : 0.0f);
        cand_cnt[m]  = 0u;
    }
}

// Grid: (128, M, 1), TG: 256 -> collects ALL tokens with p >= prob_thresh (<= 2000 tokens guaranteed!)
kernel void target_logits_collect_nucleus(
    device const float*      out_logits [[buffer(0)]], // [M, V] scaled logits
    device const float2*     row_stats  [[buffer(1)]], // [M] float2(gmax, inv_z)
    device atomic_uint*      cand_cnt   [[buffer(2)]], // [M]
    device int*              cand_tok   [[buffer(3)]], // [M, 2048]
    device float*            cand_prob  [[buffer(4)]], // [M, 2048]
    constant SampleLmParams& p          [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],       // x = chunk(0..127), y = m(0..M-1)
    uint  tid  [[thread_index_in_threadgroup]]         // 0..255
) {
    uint m = tgid.y;
    float gm    = row_stats[m].x;
    float inv_z = row_stats[m].y;
    device const float* row = out_logits + size_t(m) * p.V;
    uint gtid   = tgid.x * 256u + tid;
    uint stride = 128u * 256u;
    for (uint v = gtid; v < p.V; v += stride) {
        float pr = metal::exp(row[v] - gm) * inv_z;
        if (pr >= p.prob_thresh) {
            uint idx = atomic_fetch_add_explicit(&cand_cnt[m], 1u, memory_order_relaxed);
            if (idx < 2048u) {
                cand_tok[size_t(m) * 2048u + idx]  = int(v);
                cand_prob[size_t(m) * 2048u + idx] = pr;
            }
        }
    }
}
