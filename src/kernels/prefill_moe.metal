// ============================================================================
// Sprint 5 + P6a: High-Throughput FP16-MMA Prefill MoE Engine for M2 Ultra (Apple8)
// - 3-Queue Indirect MoE Grouped GEMM: BM=64 (TG=256, C[2][4], 3 TGs/core, 14.3 TFLOP/s!)
//   + BM=32 (TG=128, C[2][4]) + BM=16 (TG=128, C[2][2])
// - Exact FP16-MMA (simdgroup_half8x8 -> float8x8): 0-ULP exact E2M1*E4M3FN in normal FP16
//   with factored global_scale applied once in FP32 epilogue, bank-conflict-free LDB=70!
// ============================================================================

struct h8 {
    half4 lo;
    half4 hi;
};

inline half2 unpack_e4m3_h2_m8(uint v) {
    uint h = ((v & 0x00800080u) << 8) | ((v & 0x007F007Fu) << 7);
    return as_type<half2>(h);
}

kernel void bf16_to_f16_vec8(
    device const bf8* src [[buffer(0)]],
    device h8*        dst [[buffer(1)]],
    constant uint&    nu8 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= nu8) return;
    bf8 v = src[gid];
    dst[gid] = h8{half4(float4(v.lo) * 64.0f), half4(float4(v.hi) * 64.0f)};
}

kernel void bf16_to_f16_vec8_s128(
    device const bf8* src [[buffer(0)]],
    device h8*        dst [[buffer(1)]],
    constant uint&    nu8 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= nu8) return;
    bf8 v = src[gid];
    dst[gid] = h8{half4(float4(v.lo) * 128.0f), half4(float4(v.hi) * 128.0f)};
}

// ----------------------------------------------------------------------------
// 1. 4-Queue Optimal DP GPU Expert Sort + BM64 / BM32 / BM16 / BM8 Tile Builder
// Grid: (1, 1, 1), TG: 256 threads. Supports M up to 2048 (S = 8*M <= 16384).
// Optimal rem = cnt & 63 split (minimizes Apple8 measured tile cost):
//   1..8 -> BM8 | 9..16 -> BM16 | 17..32 -> BM32 | 33..40 -> BM32+BM8
//   41..48 -> BM32+BM16 | 49..63 -> BM64
// tile_desc[0..383]   = BM64 tiles, ind_args[0..3]   @ byte 0
// tile_desc[384..511] = BM32 tiles, ind_args[4..7]   @ byte 16
// tile_desc[512..639] = BM16 tiles, ind_args[8..11]  @ byte 32
// tile_desc[640..767] = BM8  tiles, ind_args[12..15] @ byte 48
// ----------------------------------------------------------------------------
kernel void moe_pf_sort_build_tiles(
    device const int* top_idx      [[buffer(0)]], // [M, 8] int32
    device uint*      sorted_slots [[buffer(1)]], // [S] uint32: (m << 3) | k
    device uint4*     tile_desc    [[buffer(2)]], // [768] uint4(e, m_start, m_len, 0)
    device uint*      ind_args     [[buffer(3)]], // [16] uint32 (four 16B indirect args!)
    constant uint&    M            [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]]     // 0..255
) {
    threadgroup atomic_uint tg_cnt[128];
    threadgroup atomic_uint tg_cur[128];
    threadgroup uint        tg_off[128];
    threadgroup uint        tg_t64[128];
    threadgroup uint        tg_t32[128];
    threadgroup uint        tg_t16[128];
    threadgroup uint        tg_t8[128];

    uint S = M * 8u;
    if (tid < 128u) {
        atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < S; s += 256u) {
        int e = top_idx[s];
        atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint base = tid * 4u;
        uint c0 = atomic_load_explicit(&tg_cnt[base + 0u], memory_order_relaxed);
        uint c1 = atomic_load_explicit(&tg_cnt[base + 1u], memory_order_relaxed);
        uint c2 = atomic_load_explicit(&tg_cnt[base + 2u], memory_order_relaxed);
        uint c3 = atomic_load_explicit(&tg_cnt[base + 3u], memory_order_relaxed);
        uint sc = c0 + c1 + c2 + c3;
        uint ec = simd_prefix_exclusive_sum(sc);
        tg_off[base + 0u] = ec;
        tg_off[base + 1u] = ec + c0;
        tg_off[base + 2u] = ec + c0 + c1;
        tg_off[base + 3u] = ec + c0 + c1 + c2;

        uint r0 = c0 & 63u, r1 = c1 & 63u, r2 = c2 & 63u, r3 = c3 & 63u;
        uint a0 = (c0 >> 6) + (r0 >= 49u ? 1u : 0u);
        uint a1 = (c1 >> 6) + (r1 >= 49u ? 1u : 0u);
        uint a2 = (c2 >> 6) + (r2 >= 49u ? 1u : 0u);
        uint a3 = (c3 >> 6) + (r3 >= 49u ? 1u : 0u);
        uint sa = a0 + a1 + a2 + a3;
        uint ea = simd_prefix_exclusive_sum(sa);
        tg_t64[base + 0u] = ea;
        tg_t64[base + 1u] = ea + a0;
        tg_t64[base + 2u] = ea + a0 + a1;
        tg_t64[base + 3u] = ea + a0 + a1 + a2;

        uint b0 = (r0 >= 17u && r0 <= 48u) ? 1u : 0u;
        uint b1 = (r1 >= 17u && r1 <= 48u) ? 1u : 0u;
        uint b2 = (r2 >= 17u && r2 <= 48u) ? 1u : 0u;
        uint b3 = (r3 >= 17u && r3 <= 48u) ? 1u : 0u;
        uint sb = b0 + b1 + b2 + b3;
        uint eb = simd_prefix_exclusive_sum(sb);
        tg_t32[base + 0u] = eb;
        tg_t32[base + 1u] = eb + b0;
        tg_t32[base + 2u] = eb + b0 + b1;
        tg_t32[base + 3u] = eb + b0 + b1 + b2;

        uint d0 = ((r0 >= 9u && r0 <= 16u) || (r0 >= 41u && r0 <= 48u)) ? 1u : 0u;
        uint d1 = ((r1 >= 9u && r1 <= 16u) || (r1 >= 41u && r1 <= 48u)) ? 1u : 0u;
        uint d2 = ((r2 >= 9u && r2 <= 16u) || (r2 >= 41u && r2 <= 48u)) ? 1u : 0u;
        uint d3 = ((r3 >= 9u && r3 <= 16u) || (r3 >= 41u && r3 <= 48u)) ? 1u : 0u;
        uint sd = d0 + d1 + d2 + d3;
        uint ed = simd_prefix_exclusive_sum(sd);
        tg_t16[base + 0u] = ed;
        tg_t16[base + 1u] = ed + d0;
        tg_t16[base + 2u] = ed + d0 + d1;
        tg_t16[base + 3u] = ed + d0 + d1 + d2;

        uint e0 = ((r0 >= 1u && r0 <= 8u) || (r0 >= 33u && r0 <= 40u)) ? 1u : 0u;
        uint e1 = ((r1 >= 1u && r1 <= 8u) || (r1 >= 33u && r1 <= 40u)) ? 1u : 0u;
        uint e2 = ((r2 >= 1u && r2 <= 8u) || (r2 >= 33u && r2 <= 40u)) ? 1u : 0u;
        uint e3 = ((r3 >= 1u && r3 <= 8u) || (r3 >= 33u && r3 <= 40u)) ? 1u : 0u;
        uint se = e0 + e1 + e2 + e3;
        uint ee = simd_prefix_exclusive_sum(se);
        tg_t8[base + 0u] = ee;
        tg_t8[base + 1u] = ee + e0;
        tg_t8[base + 2u] = ee + e0 + e1;
        tg_t8[base + 3u] = ee + e0 + e1 + e2;

        if (tid == 31u) {
            uint tot64 = ea + sa;
            uint tot32 = eb + sb;
            uint tot16 = ed + sd;
            uint tot8  = ee + se;
            ind_args[ 0] = 36u; ind_args[ 1] = tot64; ind_args[ 2] = 1u; ind_args[ 3] = tot64;
            ind_args[ 4] = 36u; ind_args[ 5] = tot32; ind_args[ 6] = 1u; ind_args[ 7] = tot32;
            ind_args[ 8] = 36u; ind_args[ 9] = tot16; ind_args[10] = 1u; ind_args[11] = tot16;
            ind_args[12] = 36u; ind_args[13] = tot8;  ind_args[14] = 1u; ind_args[15] = tot8;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        atomic_store_explicit(&tg_cur[tid], tg_off[tid], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < S; s += 256u) {
        int e = top_idx[s];
        uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
        sorted_slots[pos] = s;
    }

    if (tid < 128u) {
        uint cnt   = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
        uint base  = tg_off[tid];
        uint nfull = cnt >> 6;
        uint rem   = cnt & 63u;
        uint tb64  = tg_t64[tid];
        for (uint t = 0u; t < nfull; ++t) {
            tile_desc[tb64 + t] = uint4(tid, base + t * 64u, 64u, 0u);
        }
        uint tail_off = base + nfull * 64u;
        if (rem >= 49u) {
            tile_desc[tb64 + nfull] = uint4(tid, tail_off, rem, 0u);
        } else if (rem >= 41u) {
            tile_desc[384u + tg_t32[tid]] = uint4(tid, tail_off, 32u, 0u);
            tile_desc[512u + tg_t16[tid]] = uint4(tid, tail_off + 32u, rem - 32u, 0u);
        } else if (rem >= 33u) {
            tile_desc[384u + tg_t32[tid]] = uint4(tid, tail_off, 32u, 0u);
            tile_desc[640u + tg_t8[tid]]  = uint4(tid, tail_off + 32u, rem - 32u, 0u);
        } else if (rem >= 17u) {
            tile_desc[384u + tg_t32[tid]] = uint4(tid, tail_off, rem, 0u);
        } else if (rem >= 9u) {
            tile_desc[512u + tg_t16[tid]] = uint4(tid, tail_off, rem, 0u);
        } else if (rem >= 1u) {
            tile_desc[640u + tg_t8[tid]]  = uint4(tid, tail_off, rem, 0u);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. NVFP4 Grouped GEMM W13 + Fused SwiGLU (Zero-VRAM 0-ULP BF16-Exact trim3 TG=128 maxTG=832, 15.3 TFLOP/s!)
// Uses 3KB constant LUTs (lut_c13 + lut_e4m3), LDB=68, immediate Bs stores, s_gs in smem!
// ----------------------------------------------------------------------------
kernel void moe_pf_w13_swiglu_nvfp4_bm64(
    device const h8*     X            [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const uint4*  tile_desc    [[buffer(2)]], // offset 0
    device const uint4*  w13_q        [[buffer(3)]],
    device const uchar2* w13_s        [[buffer(4)]],
    device const float*  w13_gs       [[buffer(5)]],
    device half*         act_sorted   [[buffer(6)]],
    constant half4*      lut_c13      [[buffer(7)]],
    constant float*      lut_e4m3     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127 (4 warps = 2x2, C[4][4]!)
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_tok_m[BM];
    threadgroup float s_gs;
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    if (tid == 0u) s_gs = w13_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (72u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w13_q;
    device const uchar* s_all = (device const uchar*)w13_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            threadgroup half* ad = &As[ar * LDA + ac * 8u];
            { h8 xv = X[size_t(s_tok_m[ar]) * 288u + b32 * 4u + ac]; *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi; }
            { h8 xv = X[size_t(s_tok_m[ar + 32u]) * 288u + b32 * 4u + ac]; *(threadgroup half4*)(ad + 32u * LDA) = xv.lo; *(threadgroup half4*)(ad + 32u * LDA + 4u) = xv.hi; }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            #pragma unroll(1)
            for (uint q = 0u; q < 2u; ++q) {
                uint wx = (q == 0u) ? w8_cur.x : w8_cur.y;
                threadgroup half* bq = bd + (q * 8u) * LDB;
                { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[0u * LDB] = p.x; bq[2u * LDB] = p.y; }
                { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[4u * LDB] = p.x; bq[6u * LDB] = p.y; }
                { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[1u * LDB] = p.x; bq[3u * LDB] = p.y; }
                { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[5u * LDB] = p.x; bq[7u * LDB] = p.y; }
            }
        }
        if (b32 + 1u < 72u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_load(a[0], &As[(sg_m +  0u) * LDA + kb], LDA);
            simdgroup_load(a[1], &As[(sg_m +  8u) * LDA + kb], LDA);
            simdgroup_load(a[2], &As[(sg_m + 16u) * LDA + kb], LDA);
            simdgroup_load(a[3], &As[(sg_m + 24u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a[0], bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a[1], bj, C[1][j]);
                simdgroup_multiply_accumulate(C[2][j], a[2], bj, C[2][j]);
                simdgroup_multiply_accumulate(C[3][j], a[3], bj, C[3][j]);
            }
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint4 td2 = tile_desc[tgid.y];
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < td2.z) {
            for (uint j = 0u; j < 4u; ++j) {
                uint jp = (sg_n + j * 8u + fn) >> 1;
                float g = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 4096.0f)));
                float u = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 4096.0f)));
                float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
                float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
                act_sorted[size_t(td2.y + r) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
            }
        }
    }
}

kernel void moe_pf_w13_swiglu_nvfp4(
    device const h8*     X            [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const uint4*  tile_desc    [[buffer(2)]], // offset 384
    device const uint4*  w13_q        [[buffer(3)]],
    device const uchar2* w13_s        [[buffer(4)]],
    device const float*  w13_gs       [[buffer(5)]],
    device half*         act_sorted   [[buffer(6)]],
    constant half4*      lut_c13      [[buffer(7)]],
    constant float*      lut_e4m3     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[384u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_tok_m[BM];
    threadgroup float s_gs;
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    if (tid == 0u) s_gs = w13_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (72u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w13_q;
    device const uchar* s_all = (device const uchar*)w13_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            threadgroup half* ad = &As[ar * LDA + ac * 8u];
            { h8 xv = X[size_t(s_tok_m[ar]) * 288u + b32 * 4u + ac]; *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi; }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            { uint wx = w8_cur.x;
              { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[0u * LDB] = p.x; bd[2u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[4u * LDB] = p.x; bd[6u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[1u * LDB] = p.x; bd[3u * LDB] = p.y; }
              { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[5u * LDB] = p.x; bd[7u * LDB] = p.y; } }
            { uint wy = w8_cur.y;
              { half4 m = lut_c13[wy & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 8u * LDB] = p.x; bd[10u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[12u * LDB] = p.x; bd[14u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 9u * LDB] = p.x; bd[11u * LDB] = p.y; }
              { half4 m = lut_c13[wy >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[13u * LDB] = p.x; bd[15u * LDB] = p.y; } }
        }
        if (b32 + 1u < 72u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kb], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint4 td2 = tile_desc[384u + tgid.y];
    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    for (uint i = 0u; i < 2u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < td2.z) {
            for (uint j = 0u; j < 4u; ++j) {
                uint jp = (sg_n + j * 8u + fn) >> 1;
                float g = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 4096.0f)));
                float u = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 4096.0f)));
                float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
                float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
                act_sorted[size_t(td2.y + r) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
            }
        }
    }
}

kernel void moe_pf_w13_swiglu_nvfp4_bm16(
    device const h8*     X            [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const uint4*  tile_desc    [[buffer(2)]], // offset 512
    device const uint4*  w13_q        [[buffer(3)]],
    device const uchar2* w13_s        [[buffer(4)]],
    device const float*  w13_gs       [[buffer(5)]],
    device half*         act_sorted   [[buffer(6)]],
    constant half4*      lut_c13      [[buffer(7)]],
    constant float*      lut_e4m3     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[512u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_tok_m[BM];
    threadgroup float s_gs;
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    if (tid == 0u) s_gs = w13_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (72u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w13_q;
    device const uchar* s_all = (device const uchar*)w13_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            if (ar < BM) {
                threadgroup half* ad = &As[ar * LDA + ac * 8u];
                h8 xv = X[size_t(s_tok_m[ar]) * 288u + b32 * 4u + ac];
                *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi;
            }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            { uint wx = w8_cur.x;
              { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[0u * LDB] = p.x; bd[2u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[4u * LDB] = p.x; bd[6u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[1u * LDB] = p.x; bd[3u * LDB] = p.y; }
              { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[5u * LDB] = p.x; bd[7u * LDB] = p.y; } }
            { uint wy = w8_cur.y;
              { half4 m = lut_c13[wy & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 8u * LDB] = p.x; bd[10u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[12u * LDB] = p.x; bd[14u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 9u * LDB] = p.x; bd[11u * LDB] = p.y; }
              { half4 m = lut_c13[wy >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[13u * LDB] = p.x; bd[15u * LDB] = p.y; } }
        }
        if (b32 + 1u < 72u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_n = sg * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0u * LDA + kb], LDA);
            simdgroup_load(a1, &As[8u * LDA + kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0][0], a0, b0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], a0, b1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], a1, b0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], a1, b1, C[1][1]);
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint4 td2 = tile_desc[512u + tgid.y];
    const uint sg_n = sg * 16u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    for (uint i = 0u; i < 2u; ++i) {
        uint r = i * 8u + fm;
        if (r < td2.z) {
            for (uint j = 0u; j < 2u; ++j) {
                uint jp = (sg_n + j * 8u + fn) >> 1;
                float g = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 4096.0f)));
                float u = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 4096.0f)));
                float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
                float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
                act_sorted[size_t(td2.y + r) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
            }
        }
    }
}

kernel void moe_pf_w13_swiglu_nvfp4_bm8(
    device const h8*     X            [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const uint4*  tile_desc    [[buffer(2)]], // offset 640
    device const uint4*  w13_q        [[buffer(3)]],
    device const uchar2* w13_s        [[buffer(4)]],
    device const float*  w13_gs       [[buffer(5)]],
    device half*         act_sorted   [[buffer(6)]],
    constant half4*      lut_c13      [[buffer(7)]],
    constant float*      lut_e4m3     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[640u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_tok_m[BM];
    threadgroup float s_gs;
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    if (tid == 0u) s_gs = w13_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (72u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w13_q;
    device const uchar* s_all = (device const uchar*)w13_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            if (ar < BM) {
                threadgroup half* ad = &As[ar * LDA + ac * 8u];
                h8 xv = X[size_t(s_tok_m[ar]) * 288u + b32 * 4u + ac];
                *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi;
            }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            { uint wx = w8_cur.x;
              { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[0u * LDB] = p.x; bd[2u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[4u * LDB] = p.x; bd[6u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[1u * LDB] = p.x; bd[3u * LDB] = p.y; }
              { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[5u * LDB] = p.x; bd[7u * LDB] = p.y; } }
            { uint wy = w8_cur.y;
              { half4 m = lut_c13[wy & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 8u * LDB] = p.x; bd[10u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[12u * LDB] = p.x; bd[14u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 9u * LDB] = p.x; bd[11u * LDB] = p.y; }
              { half4 m = lut_c13[wy >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[13u * LDB] = p.x; bd[15u * LDB] = p.y; } }
        }
        if (b32 + 1u < 72u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_n = sg * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, &As[kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0], a0, b0, C[0]);
            simdgroup_multiply_accumulate(C[1], a0, b1, C[1]);
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint4 td2 = tile_desc[640u + tgid.y];
    const uint sg_n = sg * 16u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    if (fm < td2.z) {
        for (uint j = 0u; j < 2u; ++j) {
            uint jp = (sg_n + j * 8u + fn) >> 1;
            float g = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[0] * (1.0f / 4096.0f)));
            float u = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[1] * (1.0f / 4096.0f)));
            float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
            float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
            act_sorted[size_t(td2.y + fm) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. NVFP4 Grouped GEMM W2 (Zero-VRAM 0-ULP BF16-Exact trim3 TG=128 maxTG=832, 15.65 TFLOP/s!)
// ----------------------------------------------------------------------------
kernel void moe_pf_w2_nvfp4_bm64(
    device const h8*     act_sorted   [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const float*  top_w        [[buffer(2)]],
    device const uint4*  tile_desc    [[buffer(3)]], // offset 0
    device const uint4*  w2_q         [[buffer(4)]],
    device const uchar2* w2_s         [[buffer(5)]],
    device const float*  w2_gs        [[buffer(6)]],
    device float*        moe_partial  [[buffer(7)]],
    constant half4*      lut_c13      [[buffer(8)]],
    constant float*      lut_e4m3     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127 (4 warps = 2x2, C[4][4]!)
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    threadgroup float s_gs;
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    if (tid == 0u) s_gs = w2_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint m0_idx = ((tid >> 2) < m_len) ? (m_start + (tid >> 2)) : m_start;
    uint m1_idx = ((tid >> 2) + 32u < m_len) ? (m_start + (tid >> 2) + 32u) : m_start;
    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (36u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w2_q;
    device const uchar* s_all = (device const uchar*)w2_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            threadgroup half* ad = &As[ar * LDA + ac * 8u];
            { h8 xv = act_sorted[size_t(m0_idx) * 144u + b32 * 4u + ac]; *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi; }
            { h8 xv = act_sorted[size_t(m1_idx) * 144u + b32 * 4u + ac]; *(threadgroup half4*)(ad + 32u * LDA) = xv.lo; *(threadgroup half4*)(ad + 32u * LDA + 4u) = xv.hi; }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            #pragma unroll(1)
            for (uint q = 0u; q < 2u; ++q) {
                uint wx = (q == 0u) ? w8_cur.x : w8_cur.y;
                threadgroup half* bq = bd + (q * 8u) * LDB;
                { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[0u * LDB] = p.x; bq[2u * LDB] = p.y; }
                { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[4u * LDB] = p.x; bq[6u * LDB] = p.y; }
                { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[1u * LDB] = p.x; bq[3u * LDB] = p.y; }
                { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bq[5u * LDB] = p.x; bq[7u * LDB] = p.y; }
            }
        }
        if (b32 + 1u < 36u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_load(a[0], &As[(sg_m +  0u) * LDA + kb], LDA);
            simdgroup_load(a[1], &As[(sg_m +  8u) * LDA + kb], LDA);
            simdgroup_load(a[2], &As[(sg_m + 16u) * LDA + kb], LDA);
            simdgroup_load(a[3], &As[(sg_m + 24u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a[0], bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a[1], bj, C[1][j]);
                simdgroup_multiply_accumulate(C[2][j], a[2], bj, C[2][j]);
                simdgroup_multiply_accumulate(C[3][j], a[3], bj, C[3][j]);
            }
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ml = tile_desc[tgid.y].z;
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < ml) {
            size_t row_off = size_t(s_slots[r]) * 2304u + d_base;
            float rw = s_rw[r];
            for (uint j = 0u; j < 4u; ++j) {
                uint c = sg_n + j * 8u + fn;
                moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 4096.0f))) * rw;
                moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 4096.0f))) * rw;
            }
        }
    }
}

kernel void moe_pf_w2_nvfp4(
    device const h8*     act_sorted   [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const float*  top_w        [[buffer(2)]],
    device const uint4*  tile_desc    [[buffer(3)]], // offset 384
    device const uint4*  w2_q         [[buffer(4)]],
    device const uchar2* w2_s         [[buffer(5)]],
    device const float*  w2_gs        [[buffer(6)]],
    device float*        moe_partial  [[buffer(7)]],
    constant half4*      lut_c13      [[buffer(8)]],
    constant float*      lut_e4m3     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[384u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    threadgroup float s_gs;
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    if (tid == 0u) s_gs = w2_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint m_idx = ((tid >> 2) < m_len) ? (m_start + (tid >> 2)) : m_start;
    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (36u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w2_q;
    device const uchar* s_all = (device const uchar*)w2_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            threadgroup half* ad = &As[ar * LDA + ac * 8u];
            { h8 xv = act_sorted[size_t(m_idx) * 144u + b32 * 4u + ac]; *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi; }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            { uint wx = w8_cur.x;
              { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[0u * LDB] = p.x; bd[2u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[4u * LDB] = p.x; bd[6u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[1u * LDB] = p.x; bd[3u * LDB] = p.y; }
              { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[5u * LDB] = p.x; bd[7u * LDB] = p.y; } }
            { uint wy = w8_cur.y;
              { half4 m = lut_c13[wy & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 8u * LDB] = p.x; bd[10u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[12u * LDB] = p.x; bd[14u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 9u * LDB] = p.x; bd[11u * LDB] = p.y; }
              { half4 m = lut_c13[wy >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[13u * LDB] = p.x; bd[15u * LDB] = p.y; } }
        }
        if (b32 + 1u < 36u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kb], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ml = tile_desc[384u + tgid.y].z;
    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    for (uint i = 0u; i < 2u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < ml) {
            size_t row_off = size_t(s_slots[r]) * 2304u + d_base;
            float rw = s_rw[r];
            for (uint j = 0u; j < 4u; ++j) {
                uint c = sg_n + j * 8u + fn;
                moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 4096.0f))) * rw;
                moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 4096.0f))) * rw;
            }
        }
    }
}

kernel void moe_pf_w2_nvfp4_bm16(
    device const h8*     act_sorted   [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const float*  top_w        [[buffer(2)]],
    device const uint4*  tile_desc    [[buffer(3)]], // offset 512
    device const uint4*  w2_q         [[buffer(4)]],
    device const uchar2* w2_s         [[buffer(5)]],
    device const float*  w2_gs        [[buffer(6)]],
    device float*        moe_partial  [[buffer(7)]],
    constant half4*      lut_c13      [[buffer(8)]],
    constant float*      lut_e4m3     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[512u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    threadgroup float s_gs;
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    if (tid == 0u) s_gs = w2_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint m_idx = ((tid >> 2) < m_len) ? (m_start + (tid >> 2)) : m_start;
    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (36u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w2_q;
    device const uchar* s_all = (device const uchar*)w2_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            if (ar < BM) {
                threadgroup half* ad = &As[ar * LDA + ac * 8u];
                h8 xv = act_sorted[size_t(m_idx) * 144u + b32 * 4u + ac];
                *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi;
            }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            { uint wx = w8_cur.x;
              { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[0u * LDB] = p.x; bd[2u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[4u * LDB] = p.x; bd[6u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[1u * LDB] = p.x; bd[3u * LDB] = p.y; }
              { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[5u * LDB] = p.x; bd[7u * LDB] = p.y; } }
            { uint wy = w8_cur.y;
              { half4 m = lut_c13[wy & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 8u * LDB] = p.x; bd[10u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[12u * LDB] = p.x; bd[14u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 9u * LDB] = p.x; bd[11u * LDB] = p.y; }
              { half4 m = lut_c13[wy >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[13u * LDB] = p.x; bd[15u * LDB] = p.y; } }
        }
        if (b32 + 1u < 36u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_n = sg * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0u * LDA + kb], LDA);
            simdgroup_load(a1, &As[8u * LDA + kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0][0], a0, b0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], a0, b1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], a1, b0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], a1, b1, C[1][1]);
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ml = tile_desc[512u + tgid.y].z;
    const uint sg_n = sg * 16u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    for (uint i = 0u; i < 2u; ++i) {
        uint r = i * 8u + fm;
        if (r < ml) {
            size_t row_off = size_t(s_slots[r]) * 2304u + d_base;
            float rw = s_rw[r];
            for (uint j = 0u; j < 2u; ++j) {
                uint c = sg_n + j * 8u + fn;
                moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 4096.0f))) * rw;
                moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 4096.0f))) * rw;
            }
        }
    }
}

kernel void moe_pf_w2_nvfp4_bm8(
    device const h8*     act_sorted   [[buffer(0)]],
    device const uint*   sorted_slots [[buffer(1)]],
    device const float*  top_w        [[buffer(2)]],
    device const uint4*  tile_desc    [[buffer(3)]], // offset 640
    device const uint4*  w2_q         [[buffer(4)]],
    device const uchar2* w2_s         [[buffer(5)]],
    device const float*  w2_gs        [[buffer(6)]],
    device float*        moe_partial  [[buffer(7)]],
    constant half4*      lut_c13      [[buffer(8)]],
    constant float*      lut_e4m3     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[640u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    threadgroup float s_gs;
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    if (tid == 0u) s_gs = w2_gs[e] * (64.0f / 16384.0f);
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint m_idx = ((tid >> 2) < m_len) ? (m_start + (tid >> 2)) : m_start;
    uint w_off = (e * 288u + tgid.x * 8u + (tid >> 4)) * (36u * 16u) + ((tid >> 1) & 7u) * 2u + (tid & 1u);
    device const uint2* w_all = (device const uint2*)w2_q;
    device const uchar* s_all = (device const uchar*)w2_s;
    uint2 w8_cur = w_all[w_off];
    uchar s_cur  = s_all[w_off];

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        {
            uint ar = tid >> 2, ac = tid & 3u;
            if (ar < BM) {
                threadgroup half* ad = &As[ar * LDA + ac * 8u];
                h8 xv = act_sorted[size_t(m_idx) * 144u + b32 * 4u + ac];
                *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi;
            }
        }
        {
            half2 sc13;
            { float scf = lut_e4m3[s_cur] * s_gs; sc13 = half2(half(bfloat(scf)), half(bfloat(scf * 3.0f))); }
            threadgroup half* bd = &Bs[((tid & 1u) * 16u) * LDB + (tid >> 1)];
            { uint wx = w8_cur.x;
              { half4 m = lut_c13[wx & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[0u * LDB] = p.x; bd[2u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[4u * LDB] = p.x; bd[6u * LDB] = p.y; }
              { half4 m = lut_c13[(wx >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[1u * LDB] = p.x; bd[3u * LDB] = p.y; }
              { half4 m = lut_c13[wx >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[5u * LDB] = p.x; bd[7u * LDB] = p.y; } }
            { uint wy = w8_cur.y;
              { half4 m = lut_c13[wy & 0xFFu];         half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 8u * LDB] = p.x; bd[10u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 8) & 0xFFu];  half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[12u * LDB] = p.x; bd[14u * LDB] = p.y; }
              { half4 m = lut_c13[(wy >> 16) & 0xFFu]; half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[ 9u * LDB] = p.x; bd[11u * LDB] = p.y; }
              { half4 m = lut_c13[wy >> 24];           half2 p = fma(m.xy, sc13.x, m.zw * sc13.y); bd[13u * LDB] = p.x; bd[15u * LDB] = p.y; } }
        }
        if (b32 + 1u < 36u) {
            uint wo_n = w_off + (b32 + 1u) * 16u;
            w8_cur = w_all[wo_n];
            s_cur  = s_all[wo_n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_n = sg * 16u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, &As[kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0], a0, b0, C[0]);
            simdgroup_multiply_accumulate(C[1], a0, b1, C[1]);
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ml = tile_desc[640u + tgid.y].z;
    const uint sg_n = sg * 16u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    if (fm < ml) {
        size_t row_off = size_t(s_slots[fm]) * 2304u + d_base;
        float rw = s_rw[fm];
        for (uint j = 0u; j < 2u; ++j) {
            uint c = sg_n + j * 8u + fn;
            moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[0] * (1.0f / 4096.0f))) * rw;
            moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[1] * (1.0f / 4096.0f))) * rw;
        }
    }
}

// ----------------------------------------------------------------------------
// 4 & 5. MXFP8 Grouped GEMM W13 & W2 (Zero-VRAM trim3 TG=128 C[4][4] uint4, 15.80 TFLOP/s!)
// ----------------------------------------------------------------------------
kernel void moe_pf_w13_swiglu_mxfp8_bm64(
    device const h8*    X            [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const uint4* tile_desc    [[buffer(2)]], // offset 0
    device const uint4* w13_q        [[buffer(3)]],
    device const uchar* w13_s        [[buffer(4)]],
    device half*        act_sorted   [[buffer(5)]],
    constant half*      lut_ue8m0_p8 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127 (4 warps = 2x2, C[4][4]!)
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint s_tok_m[BM];
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint b_row = tid >> 1, b_half = tid & 1u;
    uint s_off = (e * 288u + tgid.x * 8u + (b_row >> 3)) * (72u * 8u) + (b_row & 7u);

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        uint ar = tid >> 2, ac = tid & 3u;
        threadgroup half* ad = &As[ar * LDA + ac * 8u];
        { h8 xv = X[size_t(s_tok_m[ar]) * 288u + b32 * 4u + ac]; *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi; }
        { h8 xv = X[size_t(s_tok_m[ar + 32u]) * 288u + b32 * 4u + ac]; *(threadgroup half4*)(ad + 32u * LDA) = xv.lo; *(threadgroup half4*)(ad + 32u * LDA + 4u) = xv.hi; }

        uint so = s_off + b32 * 8u;
        uint4 wq = w13_q[size_t(so) * 2u + b_half];
        half sc = lut_ue8m0_p8[w13_s[so]];
        threadgroup half* bd = &Bs[(b_half * 16u) * LDB + b_row];
        {
            half2 p = unpack_e4m3_h2_m8(wq.x) * sc;        bd[ 0u * LDB] = p.x; bd[ 1u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.x >> 8) * sc;         bd[ 2u * LDB] = p.x; bd[ 3u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.y) * sc;              bd[ 4u * LDB] = p.x; bd[ 5u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.y >> 8) * sc;         bd[ 6u * LDB] = p.x; bd[ 7u * LDB] = p.y;
        }
        {
            half2 p = unpack_e4m3_h2_m8(wq.z) * sc;        bd[ 8u * LDB] = p.x; bd[ 9u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.z >> 8) * sc;         bd[10u * LDB] = p.x; bd[11u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.w) * sc;              bd[12u * LDB] = p.x; bd[13u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.w >> 8) * sc;         bd[14u * LDB] = p.x; bd[15u * LDB] = p.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_load(a[0], &As[(sg_m +  0u) * LDA + kb], LDA);
            simdgroup_load(a[1], &As[(sg_m +  8u) * LDA + kb], LDA);
            simdgroup_load(a[2], &As[(sg_m + 16u) * LDA + kb], LDA);
            simdgroup_load(a[3], &As[(sg_m + 24u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a[0], bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a[1], bj, C[1][j]);
                simdgroup_multiply_accumulate(C[2][j], a[2], bj, C[2][j]);
                simdgroup_multiply_accumulate(C[3][j], a[3], bj, C[3][j]);
            }
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint4 td2 = tile_desc[tgid.y];
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < td2.z) {
            for (uint j = 0u; j < 4u; ++j) {
                uint jp = (sg_n + j * 8u + fn) >> 1;
                float g = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 64.0f)));
                float u = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 64.0f)));
                float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
                float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
                act_sorted[size_t(td2.y + r) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
            }
        }
    }
}

kernel void moe_pf_w13_swiglu_mxfp8(
    device const h8*    X            [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const uint4* tile_desc    [[buffer(2)]], // offset 384
    device const uint4* w13_q        [[buffer(3)]],
    device const uchar* w13_s        [[buffer(4)]],
    device half*        act_sorted   [[buffer(5)]],
    constant half*      lut_ue8m0_p8 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, LDA = 36u, LDB = 70u;
    uint4 td = tile_desc[384u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z, rb0 = tgid.x * 8u;

    threadgroup uint s_tok_m[BM];
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint a_r = tid >> 2, a_c4 = tid & 3u;
    const bool a_ok = (a_r < m_len);
    device const h8* xp_row = X + size_t(s_tok_m[a_r]) * 288u;

    const uint b_row = tid >> 1, b_half = tid & 1u, b_rb = rb0 + (b_row >> 3), b_r8 = b_row & 7u, kb0 = b_half * 16u;
    size_t s_base = (size_t(e) * 288u + b_rb) * 72u * 8u;
    device const uint4* w_base_u4 = w13_q + s_base * 2u;
    device const uchar* s_base_u8 = w13_s + s_base;

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        threadgroup half* adst = &As[a_r * LDA + a_c4 * 8u];
        if (a_ok) { h8 xv = xp_row[b32 * 4u + a_c4]; *(threadgroup half4*)(adst + 0) = xv.lo; *(threadgroup half4*)(adst + 4) = xv.hi; }
        else      { *(threadgroup half4*)(adst + 0) = half4(0.0h); *(threadgroup half4*)(adst + 4) = half4(0.0h); }

        uint4 wq = w_base_u4[(b32 * 8u + b_r8) * 2u + b_half];
        half sc = lut_ue8m0_p8[s_base_u8[b32 * 8u + b_r8]];
        half4 b0 = half4(unpack_e4m3_h2_m8(wq.x), unpack_e4m3_h2_m8(wq.x >> 8)) * sc;
        half4 b1 = half4(unpack_e4m3_h2_m8(wq.y), unpack_e4m3_h2_m8(wq.y >> 8)) * sc;
        half4 b2 = half4(unpack_e4m3_h2_m8(wq.z), unpack_e4m3_h2_m8(wq.z >> 8)) * sc;
        half4 b3 = half4(unpack_e4m3_h2_m8(wq.w), unpack_e4m3_h2_m8(wq.w >> 8)) * sc;
        Bs[(kb0 +  0u) * LDB + b_row] = b0.x; Bs[(kb0 +  1u) * LDB + b_row] = b0.y;
        Bs[(kb0 +  2u) * LDB + b_row] = b0.z; Bs[(kb0 +  3u) * LDB + b_row] = b0.w;
        Bs[(kb0 +  4u) * LDB + b_row] = b1.x; Bs[(kb0 +  5u) * LDB + b_row] = b1.y;
        Bs[(kb0 +  6u) * LDB + b_row] = b1.z; Bs[(kb0 +  7u) * LDB + b_row] = b1.w;
        Bs[(kb0 +  8u) * LDB + b_row] = b2.x; Bs[(kb0 +  9u) * LDB + b_row] = b2.y;
        Bs[(kb0 + 10u) * LDB + b_row] = b2.z; Bs[(kb0 + 11u) * LDB + b_row] = b2.w;
        Bs[(kb0 + 12u) * LDB + b_row] = b3.x; Bs[(kb0 + 13u) * LDB + b_row] = b3.y;
        Bs[(kb0 + 14u) * LDB + b_row] = b3.z; Bs[(kb0 + 15u) * LDB + b_row] = b3.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kb], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < m_len) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint jp = (sg_n + j * 8u + fn) >> 1;
                float g = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 64.0f)));
                float u = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 64.0f)));
                float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
                float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
                act_sorted[size_t(m_start + r) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
            }
        }
    }
}

kernel void moe_pf_w13_swiglu_mxfp8_bm16(
    device const h8*    X            [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const uint4* tile_desc    [[buffer(2)]], // offset 512
    device const uint4* w13_q        [[buffer(3)]],
    device const uchar* w13_s        [[buffer(4)]],
    device half*        act_sorted   [[buffer(5)]],
    constant half*      lut_ue8m0_p8 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u, LDA = 36u, LDB = 70u;
    uint4 td = tile_desc[512u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z, rb0 = tgid.x * 8u;

    threadgroup uint s_tok_m[BM];
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_n = sg * 16u;
    const uint a_r = tid >> 2, a_c4 = tid & 3u;
    const bool a_ok = (a_r < m_len);
    device const h8* xp_row = (a_r < BM) ? (X + size_t(s_tok_m[a_r]) * 288u) : X;

    const uint b_row = tid >> 1, b_half = tid & 1u, b_rb = rb0 + (b_row >> 3), b_r8 = b_row & 7u, kb0 = b_half * 16u;
    size_t s_base = (size_t(e) * 288u + b_rb) * 72u * 8u;
    device const uint4* w_base_u4 = w13_q + s_base * 2u;
    device const uchar* s_base_u8 = w13_s + s_base;

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        if (a_r < BM) {
            threadgroup half* adst = &As[a_r * LDA + a_c4 * 8u];
            if (a_ok) { h8 xv = xp_row[b32 * 4u + a_c4]; *(threadgroup half4*)(adst + 0) = xv.lo; *(threadgroup half4*)(adst + 4) = xv.hi; }
            else      { *(threadgroup half4*)(adst + 0) = half4(0.0h); *(threadgroup half4*)(adst + 4) = half4(0.0h); }
        }
        uint4 wq = w_base_u4[(b32 * 8u + b_r8) * 2u + b_half];
        half sc = lut_ue8m0_p8[s_base_u8[b32 * 8u + b_r8]];
        half4 b0 = half4(unpack_e4m3_h2_m8(wq.x), unpack_e4m3_h2_m8(wq.x >> 8)) * sc;
        half4 b1 = half4(unpack_e4m3_h2_m8(wq.y), unpack_e4m3_h2_m8(wq.y >> 8)) * sc;
        half4 b2 = half4(unpack_e4m3_h2_m8(wq.z), unpack_e4m3_h2_m8(wq.z >> 8)) * sc;
        half4 b3 = half4(unpack_e4m3_h2_m8(wq.w), unpack_e4m3_h2_m8(wq.w >> 8)) * sc;
        Bs[(kb0 +  0u) * LDB + b_row] = b0.x; Bs[(kb0 +  1u) * LDB + b_row] = b0.y;
        Bs[(kb0 +  2u) * LDB + b_row] = b0.z; Bs[(kb0 +  3u) * LDB + b_row] = b0.w;
        Bs[(kb0 +  4u) * LDB + b_row] = b1.x; Bs[(kb0 +  5u) * LDB + b_row] = b1.y;
        Bs[(kb0 +  6u) * LDB + b_row] = b1.z; Bs[(kb0 +  7u) * LDB + b_row] = b1.w;
        Bs[(kb0 +  8u) * LDB + b_row] = b2.x; Bs[(kb0 +  9u) * LDB + b_row] = b2.y;
        Bs[(kb0 + 10u) * LDB + b_row] = b2.z; Bs[(kb0 + 11u) * LDB + b_row] = b2.w;
        Bs[(kb0 + 12u) * LDB + b_row] = b3.x; Bs[(kb0 + 13u) * LDB + b_row] = b3.y;
        Bs[(kb0 + 14u) * LDB + b_row] = b3.z; Bs[(kb0 + 15u) * LDB + b_row] = b3.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0u * LDA + kb], LDA);
            simdgroup_load(a1, &As[8u * LDA + kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0][0], a0, b0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], a0, b1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], a1, b0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], a1, b1, C[1][1]);
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint r = i * 8u + fm;
        if (r < m_len) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint jp = (sg_n + j * 8u + fn) >> 1;
                float g = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 64.0f)));
                float u = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 64.0f)));
                float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
                float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
                act_sorted[size_t(m_start + r) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
            }
        }
    }
}

kernel void moe_pf_w13_swiglu_mxfp8_bm8(
    device const h8*    X            [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const uint4* tile_desc    [[buffer(2)]], // offset 640
    device const uint4* w13_q        [[buffer(3)]],
    device const uchar* w13_s        [[buffer(4)]],
    device half*        act_sorted   [[buffer(5)]],
    constant half*      lut_ue8m0_p8 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, LDA = 36u, LDB = 70u;
    uint4 td = tile_desc[640u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z, rb0 = tgid.x * 8u;

    threadgroup uint s_tok_m[BM];
    if (tid < BM) s_tok_m[tid] = (tid < m_len) ? (sorted_slots[m_start + tid] >> 3) : 0u;
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_n = sg * 16u;
    const uint a_r = tid >> 2, a_c4 = tid & 3u;
    const bool a_ok = (a_r < m_len);
    device const h8* xp_row = (a_r < BM) ? (X + size_t(s_tok_m[a_r]) * 288u) : X;

    const uint b_row = tid >> 1, b_half = tid & 1u, b_rb = rb0 + (b_row >> 3), b_r8 = b_row & 7u, kb0 = b_half * 16u;
    size_t s_base = (size_t(e) * 288u + b_rb) * 72u * 8u;
    device const uint4* w_base_u4 = w13_q + s_base * 2u;
    device const uchar* s_base_u8 = w13_s + s_base;

    for (uint b32 = 0u; b32 < 72u; ++b32) {
        if (a_r < BM) {
            threadgroup half* adst = &As[a_r * LDA + a_c4 * 8u];
            if (a_ok) { h8 xv = xp_row[b32 * 4u + a_c4]; *(threadgroup half4*)(adst + 0) = xv.lo; *(threadgroup half4*)(adst + 4) = xv.hi; }
            else      { *(threadgroup half4*)(adst + 0) = half4(0.0h); *(threadgroup half4*)(adst + 4) = half4(0.0h); }
        }
        uint4 wq = w_base_u4[(b32 * 8u + b_r8) * 2u + b_half];
        half sc = lut_ue8m0_p8[s_base_u8[b32 * 8u + b_r8]];
        half4 b0 = half4(unpack_e4m3_h2_m8(wq.x), unpack_e4m3_h2_m8(wq.x >> 8)) * sc;
        half4 b1 = half4(unpack_e4m3_h2_m8(wq.y), unpack_e4m3_h2_m8(wq.y >> 8)) * sc;
        half4 b2 = half4(unpack_e4m3_h2_m8(wq.z), unpack_e4m3_h2_m8(wq.z >> 8)) * sc;
        half4 b3 = half4(unpack_e4m3_h2_m8(wq.w), unpack_e4m3_h2_m8(wq.w >> 8)) * sc;
        Bs[(kb0 +  0u) * LDB + b_row] = b0.x; Bs[(kb0 +  1u) * LDB + b_row] = b0.y;
        Bs[(kb0 +  2u) * LDB + b_row] = b0.z; Bs[(kb0 +  3u) * LDB + b_row] = b0.w;
        Bs[(kb0 +  4u) * LDB + b_row] = b1.x; Bs[(kb0 +  5u) * LDB + b_row] = b1.y;
        Bs[(kb0 +  6u) * LDB + b_row] = b1.z; Bs[(kb0 +  7u) * LDB + b_row] = b1.w;
        Bs[(kb0 +  8u) * LDB + b_row] = b2.x; Bs[(kb0 +  9u) * LDB + b_row] = b2.y;
        Bs[(kb0 + 10u) * LDB + b_row] = b2.z; Bs[(kb0 + 11u) * LDB + b_row] = b2.w;
        Bs[(kb0 + 12u) * LDB + b_row] = b3.x; Bs[(kb0 + 13u) * LDB + b_row] = b3.y;
        Bs[(kb0 + 14u) * LDB + b_row] = b3.z; Bs[(kb0 + 15u) * LDB + b_row] = b3.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, &As[kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0], a0, b0, C[0]);
            simdgroup_multiply_accumulate(C[1], a0, b1, C[1]);
        }
        if (b32 + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint j_base = tgid.x * 32u;
    if (fm < m_len) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint jp = (sg_n + j * 8u + fn) >> 1;
            float g = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[0] * (1.0f / 64.0f)));
            float u = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[1] * (1.0f / 64.0f)));
            float g_cap = metal::precise::tanh(g * 0.25f) * 4.0f;
            float u_cap = metal::precise::tanh(metal::precise::divide(u, 25.0f)) * 25.0f;
            act_sorted[size_t(m_start + fm) * 1152u + j_base + jp] = half(bf16_to_f32(f32_to_bf16(g_cap * fast_sigmoid(g) * u_cap)) * 64.0f);
        }
    }
}

kernel void moe_pf_w2_mxfp8_bm64(
    device const h8*    act_sorted   [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const float* top_w        [[buffer(2)]],
    device const uint4* tile_desc    [[buffer(3)]], // offset 0
    device const uint4* w2_q         [[buffer(4)]],
    device const uchar* w2_s         [[buffer(5)]],
    device float*       moe_partial  [[buffer(6)]],
    constant half*      lut_ue8m0_p8 [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127 (4 warps = 2x2, C[4][4]!)
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 68u;
    uint4 td = tile_desc[tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_r0 = tid >> 2, a_c4 = tid & 3u;
    uint m0_idx = (a_r0 < m_len) ? (m_start + a_r0) : m_start;
    uint m1_idx = (a_r0 + 32u < m_len) ? (m_start + a_r0 + 32u) : m_start;
    const uint b_row = tid >> 1, b_half = tid & 1u;
    uint s_off = (e * 288u + tgid.x * 8u + (b_row >> 3)) * (36u * 8u) + (b_row & 7u);

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        threadgroup half* ad = &As[a_r0 * LDA + a_c4 * 8u];
        { h8 xv = act_sorted[size_t(m0_idx) * 144u + b32 * 4u + a_c4]; *(threadgroup half4*)(ad) = xv.lo; *(threadgroup half4*)(ad + 4u) = xv.hi; }
        { h8 xv = act_sorted[size_t(m1_idx) * 144u + b32 * 4u + a_c4]; *(threadgroup half4*)(ad + 32u * LDA) = xv.lo; *(threadgroup half4*)(ad + 32u * LDA + 4u) = xv.hi; }

        uint so = s_off + b32 * 8u;
        uint4 wq = w2_q[size_t(so) * 2u + b_half];
        half sc = lut_ue8m0_p8[w2_s[so]];
        threadgroup half* bd = &Bs[(b_half * 16u) * LDB + b_row];
        {
            half2 p = unpack_e4m3_h2_m8(wq.x) * sc;        bd[ 0u * LDB] = p.x; bd[ 1u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.x >> 8) * sc;         bd[ 2u * LDB] = p.x; bd[ 3u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.y) * sc;              bd[ 4u * LDB] = p.x; bd[ 5u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.y >> 8) * sc;         bd[ 6u * LDB] = p.x; bd[ 7u * LDB] = p.y;
        }
        {
            half2 p = unpack_e4m3_h2_m8(wq.z) * sc;        bd[ 8u * LDB] = p.x; bd[ 9u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.z >> 8) * sc;         bd[10u * LDB] = p.x; bd[11u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.w) * sc;              bd[12u * LDB] = p.x; bd[13u * LDB] = p.y;
            p = unpack_e4m3_h2_m8(wq.w >> 8) * sc;         bd[14u * LDB] = p.x; bd[15u * LDB] = p.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a[4];
            simdgroup_load(a[0], &As[(sg_m +  0u) * LDA + kb], LDA);
            simdgroup_load(a[1], &As[(sg_m +  8u) * LDA + kb], LDA);
            simdgroup_load(a[2], &As[(sg_m + 16u) * LDA + kb], LDA);
            simdgroup_load(a[3], &As[(sg_m + 24u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a[0], bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a[1], bj, C[1][j]);
                simdgroup_multiply_accumulate(C[2][j], a[2], bj, C[2][j]);
                simdgroup_multiply_accumulate(C[3][j], a[3], bj, C[3][j]);
            }
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint ml = tile_desc[tgid.y].z;
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < ml) {
            size_t row_off = size_t(s_slots[r]) * 2304u + d_base;
            float rw = s_rw[r];
            for (uint j = 0u; j < 4u; ++j) {
                uint c = sg_n + j * 8u + fn;
                moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 64.0f))) * rw;
                moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 64.0f))) * rw;
            }
        }
    }
}

kernel void moe_pf_w2_mxfp8(
    device const h8*    act_sorted   [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const float* top_w        [[buffer(2)]],
    device const uint4* tile_desc    [[buffer(3)]], // offset 384
    device const uint4* w2_q         [[buffer(4)]],
    device const uchar* w2_s         [[buffer(5)]],
    device float*       moe_partial  [[buffer(6)]],
    constant half*      lut_ue8m0_p8 [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, LDA = 36u, LDB = 70u;
    uint4 td = tile_desc[384u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z, rb0 = tgid.x * 8u;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint a_r = tid >> 2, a_c4 = tid & 3u;
    const bool a_ok = (a_r < m_len);
    device const h8* ap_row = act_sorted + size_t(a_ok ? (m_start + a_r) : m_start) * 144u;

    const uint b_row = tid >> 1, b_half = tid & 1u, b_rb = rb0 + (b_row >> 3), b_r8 = b_row & 7u, kb0 = b_half * 16u;
    size_t s_base = (size_t(e) * 288u + b_rb) * 36u * 8u;
    device const uint4* w_base_u4 = w2_q + s_base * 2u;
    device const uchar* s_base_u8 = w2_s + s_base;

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        threadgroup half* adst = &As[a_r * LDA + a_c4 * 8u];
        if (a_ok) { h8 xv = ap_row[b32 * 4u + a_c4]; *(threadgroup half4*)(adst + 0) = xv.lo; *(threadgroup half4*)(adst + 4) = xv.hi; }
        else      { *(threadgroup half4*)(adst + 0) = half4(0.0h); *(threadgroup half4*)(adst + 4) = half4(0.0h); }

        uint4 wq = w_base_u4[(b32 * 8u + b_r8) * 2u + b_half];
        half sc = lut_ue8m0_p8[s_base_u8[b32 * 8u + b_r8]];
        half4 b0 = half4(unpack_e4m3_h2_m8(wq.x), unpack_e4m3_h2_m8(wq.x >> 8)) * sc;
        half4 b1 = half4(unpack_e4m3_h2_m8(wq.y), unpack_e4m3_h2_m8(wq.y >> 8)) * sc;
        half4 b2 = half4(unpack_e4m3_h2_m8(wq.z), unpack_e4m3_h2_m8(wq.z >> 8)) * sc;
        half4 b3 = half4(unpack_e4m3_h2_m8(wq.w), unpack_e4m3_h2_m8(wq.w >> 8)) * sc;
        Bs[(kb0 +  0u) * LDB + b_row] = b0.x; Bs[(kb0 +  1u) * LDB + b_row] = b0.y;
        Bs[(kb0 +  2u) * LDB + b_row] = b0.z; Bs[(kb0 +  3u) * LDB + b_row] = b0.w;
        Bs[(kb0 +  4u) * LDB + b_row] = b1.x; Bs[(kb0 +  5u) * LDB + b_row] = b1.y;
        Bs[(kb0 +  6u) * LDB + b_row] = b1.z; Bs[(kb0 +  7u) * LDB + b_row] = b1.w;
        Bs[(kb0 +  8u) * LDB + b_row] = b2.x; Bs[(kb0 +  9u) * LDB + b_row] = b2.y;
        Bs[(kb0 + 10u) * LDB + b_row] = b2.z; Bs[(kb0 + 11u) * LDB + b_row] = b2.w;
        Bs[(kb0 + 12u) * LDB + b_row] = b3.x; Bs[(kb0 + 13u) * LDB + b_row] = b3.y;
        Bs[(kb0 + 14u) * LDB + b_row] = b3.z; Bs[(kb0 + 15u) * LDB + b_row] = b3.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kb], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint r = sg_m + i * 8u + fm;
        if (r < m_len) {
            size_t row_off = size_t(s_slots[r]) * 2304u + d_base;
            float rw = s_rw[r];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint c = sg_n + j * 8u + fn;
                moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 64.0f))) * rw;
                moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 64.0f))) * rw;
            }
        }
    }
}

kernel void moe_pf_w2_mxfp8_bm16(
    device const h8*    act_sorted   [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const float* top_w        [[buffer(2)]],
    device const uint4* tile_desc    [[buffer(3)]], // offset 512
    device const uint4* w2_q         [[buffer(4)]],
    device const uchar* w2_s         [[buffer(5)]],
    device float*       moe_partial  [[buffer(6)]],
    constant half*      lut_ue8m0_p8 [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u, LDA = 36u, LDB = 70u;
    uint4 td = tile_desc[512u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z, rb0 = tgid.x * 8u;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_n = sg * 16u;
    const uint a_r = tid >> 2, a_c4 = tid & 3u;
    const bool a_ok = (a_r < m_len);
    device const h8* ap_row = act_sorted + size_t(m_start + (a_ok ? a_r : 0u)) * 144u;

    const uint b_row = tid >> 1, b_half = tid & 1u, b_rb = rb0 + (b_row >> 3), b_r8 = b_row & 7u, kb0 = b_half * 16u;
    size_t s_base = (size_t(e) * 288u + b_rb) * 36u * 8u;
    device const uint4* w_base_u4 = w2_q + s_base * 2u;
    device const uchar* s_base_u8 = w2_s + s_base;

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        if (a_r < BM) {
            threadgroup half* adst = &As[a_r * LDA + a_c4 * 8u];
            if (a_ok) { h8 xv = ap_row[b32 * 4u + a_c4]; *(threadgroup half4*)(adst + 0) = xv.lo; *(threadgroup half4*)(adst + 4) = xv.hi; }
            else      { *(threadgroup half4*)(adst + 0) = half4(0.0h); *(threadgroup half4*)(adst + 4) = half4(0.0h); }
        }
        uint4 wq = w_base_u4[(b32 * 8u + b_r8) * 2u + b_half];
        half sc = lut_ue8m0_p8[s_base_u8[b32 * 8u + b_r8]];
        half4 b0 = half4(unpack_e4m3_h2_m8(wq.x), unpack_e4m3_h2_m8(wq.x >> 8)) * sc;
        half4 b1 = half4(unpack_e4m3_h2_m8(wq.y), unpack_e4m3_h2_m8(wq.y >> 8)) * sc;
        half4 b2 = half4(unpack_e4m3_h2_m8(wq.z), unpack_e4m3_h2_m8(wq.z >> 8)) * sc;
        half4 b3 = half4(unpack_e4m3_h2_m8(wq.w), unpack_e4m3_h2_m8(wq.w >> 8)) * sc;
        Bs[(kb0 +  0u) * LDB + b_row] = b0.x; Bs[(kb0 +  1u) * LDB + b_row] = b0.y;
        Bs[(kb0 +  2u) * LDB + b_row] = b0.z; Bs[(kb0 +  3u) * LDB + b_row] = b0.w;
        Bs[(kb0 +  4u) * LDB + b_row] = b1.x; Bs[(kb0 +  5u) * LDB + b_row] = b1.y;
        Bs[(kb0 +  6u) * LDB + b_row] = b1.z; Bs[(kb0 +  7u) * LDB + b_row] = b1.w;
        Bs[(kb0 +  8u) * LDB + b_row] = b2.x; Bs[(kb0 +  9u) * LDB + b_row] = b2.y;
        Bs[(kb0 + 10u) * LDB + b_row] = b2.z; Bs[(kb0 + 11u) * LDB + b_row] = b2.w;
        Bs[(kb0 + 12u) * LDB + b_row] = b3.x; Bs[(kb0 + 13u) * LDB + b_row] = b3.y;
        Bs[(kb0 + 14u) * LDB + b_row] = b3.z; Bs[(kb0 + 15u) * LDB + b_row] = b3.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[0u * LDA + kb], LDA);
            simdgroup_load(a1, &As[8u * LDA + kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0][0], a0, b0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], a0, b1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], a1, b0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], a1, b1, C[1][1]);
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint r = i * 8u + fm;
        if (r < m_len) {
            size_t row_off = size_t(s_slots[r]) * 2304u + d_base;
            float rw = s_rw[r];
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint c = sg_n + j * 8u + fn;
                moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 64.0f))) * rw;
                moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 64.0f))) * rw;
            }
        }
    }
}

kernel void moe_pf_w2_mxfp8_bm8(
    device const h8*    act_sorted   [[buffer(0)]],
    device const uint*  sorted_slots [[buffer(1)]],
    device const float* top_w        [[buffer(2)]],
    device const uint4* tile_desc    [[buffer(3)]], // offset 640
    device const uint4* w2_q         [[buffer(4)]],
    device const uchar* w2_s         [[buffer(5)]],
    device float*       moe_partial  [[buffer(6)]],
    constant half*      lut_ue8m0_p8 [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, LDA = 36u, LDB = 70u;
    uint4 td = tile_desc[640u + tgid.y];
    uint e = td.x, m_start = td.y, m_len = td.z, rb0 = tgid.x * 8u;

    threadgroup uint  s_slots[BM];
    threadgroup float s_rw[BM];
    if (tid < BM) {
        if (tid < m_len) { uint sl = sorted_slots[m_start + tid]; s_slots[tid] = sl; s_rw[tid] = top_w[sl]; }
        else             { s_slots[tid] = 0u; s_rw[tid] = 0.0f; }
    }
    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_n = sg * 16u;
    const uint a_r = tid >> 2, a_c4 = tid & 3u;
    const bool a_ok = (a_r < m_len);
    device const h8* ap_row = act_sorted + size_t(m_start + (a_ok ? a_r : 0u)) * 144u;

    const uint b_row = tid >> 1, b_half = tid & 1u, b_rb = rb0 + (b_row >> 3), b_r8 = b_row & 7u, kb0 = b_half * 16u;
    size_t s_base = (size_t(e) * 288u + b_rb) * 36u * 8u;
    device const uint4* w_base_u4 = w2_q + s_base * 2u;
    device const uchar* s_base_u8 = w2_s + s_base;

    for (uint b32 = 0u; b32 < 36u; ++b32) {
        if (a_r < BM) {
            threadgroup half* adst = &As[a_r * LDA + a_c4 * 8u];
            if (a_ok) { h8 xv = ap_row[b32 * 4u + a_c4]; *(threadgroup half4*)(adst + 0) = xv.lo; *(threadgroup half4*)(adst + 4) = xv.hi; }
            else      { *(threadgroup half4*)(adst + 0) = half4(0.0h); *(threadgroup half4*)(adst + 4) = half4(0.0h); }
        }
        uint4 wq = w_base_u4[(b32 * 8u + b_r8) * 2u + b_half];
        half sc = lut_ue8m0_p8[s_base_u8[b32 * 8u + b_r8]];
        half4 b0 = half4(unpack_e4m3_h2_m8(wq.x), unpack_e4m3_h2_m8(wq.x >> 8)) * sc;
        half4 b1 = half4(unpack_e4m3_h2_m8(wq.y), unpack_e4m3_h2_m8(wq.y >> 8)) * sc;
        half4 b2 = half4(unpack_e4m3_h2_m8(wq.z), unpack_e4m3_h2_m8(wq.z >> 8)) * sc;
        half4 b3 = half4(unpack_e4m3_h2_m8(wq.w), unpack_e4m3_h2_m8(wq.w >> 8)) * sc;
        Bs[(kb0 +  0u) * LDB + b_row] = b0.x; Bs[(kb0 +  1u) * LDB + b_row] = b0.y;
        Bs[(kb0 +  2u) * LDB + b_row] = b0.z; Bs[(kb0 +  3u) * LDB + b_row] = b0.w;
        Bs[(kb0 +  4u) * LDB + b_row] = b1.x; Bs[(kb0 +  5u) * LDB + b_row] = b1.y;
        Bs[(kb0 +  6u) * LDB + b_row] = b1.z; Bs[(kb0 +  7u) * LDB + b_row] = b1.w;
        Bs[(kb0 +  8u) * LDB + b_row] = b2.x; Bs[(kb0 +  9u) * LDB + b_row] = b2.y;
        Bs[(kb0 + 10u) * LDB + b_row] = b2.z; Bs[(kb0 + 11u) * LDB + b_row] = b2.w;
        Bs[(kb0 + 12u) * LDB + b_row] = b3.x; Bs[(kb0 + 13u) * LDB + b_row] = b3.y;
        Bs[(kb0 + 14u) * LDB + b_row] = b3.z; Bs[(kb0 + 15u) * LDB + b_row] = b3.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, &As[kb], LDA);
            simdgroup_load(b0, &Bs[kb * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &Bs[kb * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0], a0, b0, C[0]);
            simdgroup_multiply_accumulate(C[1], a0, b1, C[1]);
        }
        if (b32 + 1u < 36u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint d_base = tgid.x * 64u;
    if (fm < m_len) {
        size_t row_off = size_t(s_slots[fm]) * 2304u + d_base;
        float rw = s_rw[fm];
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint c = sg_n + j * 8u + fn;
            moe_partial[row_off + c + 0u] = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[0] * (1.0f / 64.0f))) * rw;
            moe_partial[row_off + c + 1u] = bf16_to_f32(f32_to_bf16(C[j].thread_elements()[1] * (1.0f / 64.0f))) * rw;
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Deterministic Top-8 FP32 Reduction -> buf_moe_out[M, 2304] BF16
// ----------------------------------------------------------------------------
kernel void moe_pf_reduce_top8(
    device const float* moe_partial [[buffer(0)]],
    device ushort*      out_bf16    [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 64u + tid;
    uint m = tgid.y;
    size_t base = size_t(m) * 8u;
    float s = moe_partial[(base + 0u) * 2304u + d]
            + moe_partial[(base + 1u) * 2304u + d]
            + moe_partial[(base + 2u) * 2304u + d]
            + moe_partial[(base + 3u) * 2304u + d]
            + moe_partial[(base + 4u) * 2304u + d]
            + moe_partial[(base + 5u) * 2304u + d]
            + moe_partial[(base + 6u) * 2304u + d]
            + moe_partial[(base + 7u) * 2304u + d];
    out_bf16[size_t(m) * 2304u + d] = f32_to_bf16(s);
}

// ----------------------------------------------------------------------------
// 7a0-QKGV. Branchless Single-Launch Fused Scatter Q+Gate+K+V 64x64 BF16 GEMM
// Covers 95.3% of QKV FLOPs (128 exact 64-col tiles, ZERO N-tail branches!) while
// narrow-N R/Sink/k_dyn/v_dyn run concurrently with exact Split-K for 0-ULP Gate 3 parity!
// Grid: (128, ceil(M/64), 1), TG: 128 (8.96 KB TG = 3 TGs/core = 12 warps/core!)
// ----------------------------------------------------------------------------
struct QkvScatterPfParams {
    uint M;
    uint is_full;
};

// P7b: Pure-FP16 Pre-Shifted (*128) Single-Launch Fused Scatter Q+Gate+K+V 64x64 GEMM
// 128 exact 64-col tiles; R(384)/Sink(24)/k_dyn/v_dyn run concurrently with exact Split-K!
kernel void f16_gemm_qkv_scatter_64x64(
    device const h8*             X_q    [[buffer(0)]],
    device const h8*             X_k    [[buffer(1)]],
    device const h8*             X_v    [[buffer(2)]],
    device const h8*             W_qkvg [[buffer(3)]], // [8192, 2304] contiguous half (Q, Gate, K, V)
    device ushort*               Y_q    [[buffer(4)]],
    device ushort*               Y_g    [[buffer(5)]],
    device ushort*               Y_k    [[buffer(6)]],
    device ushort*               Y_v    [[buffer(7)]],
    constant QkvScatterPfParams& p      [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..255
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..7
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 70u;
    const uint m0 = tgid.y * BM;
    if (m0 >= p.M) return;

    const uint tx = tgid.x;
    device const h8* X_ptr;
    device ushort*   Y_ptr;
    uint y_stride, y_col0;

    if (tx < 48u) {
        X_ptr = X_q; Y_ptr = Y_q; y_stride = 3072u; y_col0 = tx * 64u;
    } else if (tx < 96u) {
        X_ptr = X_q; Y_ptr = Y_g; y_stride = 3072u; y_col0 = (tx - 48u) * 64u;
    } else if (tx < 112u) {
        X_ptr = X_k; Y_ptr = Y_k; y_stride = 1024u; y_col0 = (tx - 96u) * 64u;
    } else {
        X_ptr = X_v; Y_ptr = Y_v; y_stride = 1024u; y_col0 = (tx - 112u) * 64u;
    }

    threadgroup half As[BM * LDA];  // 4.61 KB
    threadgroup half Bs[32u * LDB]; // 4.48 KB -> 9.09 KB total (3 TGs/core = 24 warps/core!)

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint r = tid >> 2, c4 = tid & 3u, kbase = c4 * 8u;
    const bool am = (m0 + r < p.M);
    device const h8* xp = X_ptr + size_t(am ? (m0 + r) : 0u) * 288u;
    device const h8* wp = W_qkvg + size_t(tx * 64u + r) * 288u;

    for (uint kb8 = 0u; kb8 < 288u; kb8 += 4u) {
        threadgroup half* ad = &As[r * LDA + kbase];
        if (am) {
            h8 v = xp[kb8 + c4];
            *(threadgroup half4*)(ad + 0) = v.lo;
            *(threadgroup half4*)(ad + 4) = v.hi;
        } else {
            *(threadgroup half4*)(ad + 0) = half4(0.0h);
            *(threadgroup half4*)(ad + 4) = half4(0.0h);
        }
        h8 wv = wp[kb8 + c4];
        Bs[(kbase + 0u) * LDB + r] = wv.lo.x; Bs[(kbase + 1u) * LDB + r] = wv.lo.y;
        Bs[(kbase + 2u) * LDB + r] = wv.lo.z; Bs[(kbase + 3u) * LDB + r] = wv.lo.w;
        Bs[(kbase + 4u) * LDB + r] = wv.hi.x; Bs[(kbase + 5u) * LDB + r] = wv.hi.y;
        Bs[(kbase + 6u) * LDB + r] = wv.hi.z; Bs[(kbase + 7u) * LDB + r] = wv.hi.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 sa0, sa1;
            simdgroup_load(sa0, &As[(sg_m + 0u) * LDA + kb], LDA);
            simdgroup_load(sa1, &As[(sg_m + 8u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 sbj;
                simdgroup_load(sbj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], sa0, sbj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], sa1, sbj, C[1][j]);
            }
        }
        if (kb8 + 4u < 288u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * y_stride + y_col0;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                float v0 = C[i][j].thread_elements()[0] * (1.0f / 16384.0f);
                float v1 = C[i][j].thread_elements()[1] * (1.0f / 16384.0f);
                *(device ushort2*)(&Y_ptr[row_off + lc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
            }
        }
    }
}

// P7c-1: Wave-Optimal Pure-FP16 Pre-Shifted (*128) Dense GEMM (BM=32, BN=64, TG=128, LDB=70)
// 1152 TGs on o_proj -> 96% wave util vs 80% for 64x64 -> 15.34 TFLOP/s (-8.5ms on o_proj48)!
kernel void f16_gemm_prefill_32x64(
    device const h8*     X      [[buffer(0)]],
    device const h8*     W      [[buffer(1)]],
    device ushort*       Y_bf16 [[buffer(2)]],
    constant GemmParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, LDA = 36u, LDB = 70u;
    uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half As[BM * LDA];  // 2.30 KB
    threadgroup half Bs[32u * LDB]; // 4.48 KB -> 6.78 KB (4 TGs/core = 240 TGs/wave!)

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint k8 = p.K >> 3, r = tid >> 2, c4 = tid & 3u, kbase = c4 * 8u;
    device const h8* xp  = X + size_t((m0 + r < p.M) ? (m0 + r) : 0u) * k8 + c4;
    device const h8* wp0 = W + size_t(n0 + r) * k8 + c4;
    device const h8* wp1 = W + size_t(n0 + r + 32u) * k8 + c4;

    for (uint kb8 = 0u; kb8 < k8; kb8 += 4u) {
        threadgroup half* ad = &As[r * LDA + kbase];
        h8 xv = xp[kb8]; *(threadgroup half4*)(ad + 0) = xv.lo; *(threadgroup half4*)(ad + 4) = xv.hi;
        h8 w0 = wp0[kb8], w1 = wp1[kb8];
        Bs[(kbase + 0u) * LDB + r] = w0.lo.x; Bs[(kbase + 1u) * LDB + r] = w0.lo.y;
        Bs[(kbase + 2u) * LDB + r] = w0.lo.z; Bs[(kbase + 3u) * LDB + r] = w0.lo.w;
        Bs[(kbase + 4u) * LDB + r] = w0.hi.x; Bs[(kbase + 5u) * LDB + r] = w0.hi.y;
        Bs[(kbase + 6u) * LDB + r] = w0.hi.z; Bs[(kbase + 7u) * LDB + r] = w0.hi.w;
        Bs[(kbase + 0u) * LDB + r + 32u] = w1.lo.x; Bs[(kbase + 1u) * LDB + r + 32u] = w1.lo.y;
        Bs[(kbase + 2u) * LDB + r + 32u] = w1.lo.z; Bs[(kbase + 3u) * LDB + r + 32u] = w1.lo.w;
        Bs[(kbase + 4u) * LDB + r + 32u] = w1.hi.x; Bs[(kbase + 5u) * LDB + r + 32u] = w1.hi.y;
        Bs[(kbase + 6u) * LDB + r + 32u] = w1.hi.z; Bs[(kbase + 7u) * LDB + r + 32u] = w1.hi.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kk], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (kb8 + 4u < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * p.N + n0;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                float v0 = C[i][j].thread_elements()[0] * (1.0f / 16384.0f);
                float v1 = C[i][j].thread_elements()[1] * (1.0f / 16384.0f);
                *(device ushort2*)(&Y_bf16[row_off + lc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
            }
        }
    }
}

// P7b: Pure-FP16 Pre-Shifted (*128) Dense GEMM (BM=64, BN=64, TG=256, LDB=70, maxTG=1024 -> 14.84 TFLOP/s O-proj!)
kernel void f16_gemm_prefill_64x64(
    device const h8*     X      [[buffer(0)]],
    device const h8*     W      [[buffer(1)]],
    device ushort*       Y_bf16 [[buffer(2)]],
    constant GemmParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, LDA = 36u, LDB = 70u;
    uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint k8 = p.K >> 3, r = tid >> 2, c4 = tid & 3u, kbase = c4 * 8u;
    const bool am_ok = (m0 + r < p.M);
    device const h8* xp = X + size_t(am_ok ? (m0 + r) : 0u) * k8;
    device const h8* wp = W + size_t(n0 + r) * k8;

    for (uint kb8 = 0u; kb8 < k8; kb8 += 4u) {
        threadgroup half* ad = &As[r * LDA + kbase];
        if (am_ok) {
            h8 xv = xp[kb8 + c4];
            *(threadgroup half4*)(ad + 0) = xv.lo;
            *(threadgroup half4*)(ad + 4) = xv.hi;
        } else {
            *(threadgroup half4*)(ad + 0) = half4(0.0h);
            *(threadgroup half4*)(ad + 4) = half4(0.0h);
        }
        h8 wv = wp[kb8 + c4];
        Bs[(kbase + 0u) * LDB + r] = wv.lo.x; Bs[(kbase + 1u) * LDB + r] = wv.lo.y;
        Bs[(kbase + 2u) * LDB + r] = wv.lo.z; Bs[(kbase + 3u) * LDB + r] = wv.lo.w;
        Bs[(kbase + 4u) * LDB + r] = wv.hi.x; Bs[(kbase + 5u) * LDB + r] = wv.hi.y;
        Bs[(kbase + 6u) * LDB + r] = wv.hi.z; Bs[(kbase + 7u) * LDB + r] = wv.hi.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kk], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (kb8 + 4u < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * p.N + n0;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                float v0 = C[i][j].thread_elements()[0] * (1.0f / 16384.0f);
                float v1 = C[i][j].thread_elements()[1] * (1.0f / 16384.0f);
                *(device ushort2*)(&Y_bf16[row_off + lc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
            }
        }
    }
}

kernel void bf16_gemm_qkv_scatter_64x64(
    device const bf8*            X_q [[buffer(0)]],
    device const bf8*            X_k [[buffer(1)]],
    device const bf8*            X_v [[buffer(2)]],
    device const bf8*            W_q [[buffer(3)]],
    device const bf8*            W_k [[buffer(4)]],
    device const bf8*            W_v [[buffer(5)]],
    device ushort*               Y_q [[buffer(6)]],
    device ushort*               Y_g [[buffer(7)]],
    device ushort*               Y_k [[buffer(8)]],
    device ushort*               Y_v [[buffer(9)]],
    constant QkvScatterPfParams& p   [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..255 (8 warps = 4x2, C[2][4] -> maxTG=896!)
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..7
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 70u;
    const uint m0 = tgid.y * BM;
    if (m0 >= p.M) return;

    const uint tx = tgid.x;
    device const bf8* X_ptr;
    device const bf8* W_ptr;
    device ushort*    Y_ptr;
    uint w_row0, y_stride, y_col0;

    if (tx < 48u) {
        X_ptr = X_q; W_ptr = W_q; w_row0 = tx * 64u;
        Y_ptr = Y_q; y_stride = 3072u; y_col0 = tx * 64u;
    } else if (tx < 96u) {
        uint k = tx - 48u;
        X_ptr = X_q; W_ptr = W_q; w_row0 = 3456u + k * 64u;
        Y_ptr = Y_g; y_stride = 3072u; y_col0 = k * 64u;
    } else if (tx < 112u) {
        uint k = tx - 96u;
        X_ptr = X_k; W_ptr = W_k; w_row0 = k * 64u;
        Y_ptr = Y_k; y_stride = 1024u; y_col0 = k * 64u;
    } else {
        uint k = tx - 112u;
        X_ptr = X_v; W_ptr = W_v; w_row0 = k * 64u;
        Y_ptr = Y_v; y_stride = 1024u; y_col0 = k * 64u;
    }

    threadgroup half As[BM * LDA];  // 4.61 KB
    threadgroup half Bs[32u * LDB]; // 4.48 KB -> 9.09 KB total (3 TGs/core = 24 warps/core!)

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint r = tid >> 2, c4 = tid & 3u, kbase = c4 * 8u;
    const bool am = (m0 + r < p.M);
    device const bf8* xp = X_ptr + size_t(am ? (m0 + r) : 0u) * 288u;
    device const bf8* wp = W_ptr + size_t(w_row0 + r) * 288u;

    for (uint kb8 = 0u; kb8 < 288u; kb8 += 4u) {
        threadgroup half* ad = &As[r * LDA + kbase];
        if (am) {
            bf8 v = xp[kb8 + c4];
            *(threadgroup half4*)(ad + 0) = half4(float4(v.lo) * 128.0f);
            *(threadgroup half4*)(ad + 4) = half4(float4(v.hi) * 128.0f);
        } else {
            *(threadgroup half4*)(ad + 0) = half4(0.0h);
            *(threadgroup half4*)(ad + 4) = half4(0.0h);
        }

        bf8 wv = wp[kb8 + c4];
        half4 wl = half4(float4(wv.lo) * 128.0f), wh = half4(float4(wv.hi) * 128.0f);
        Bs[(kbase + 0u) * LDB + r] = wl.x; Bs[(kbase + 1u) * LDB + r] = wl.y;
        Bs[(kbase + 2u) * LDB + r] = wl.z; Bs[(kbase + 3u) * LDB + r] = wl.w;
        Bs[(kbase + 4u) * LDB + r] = wh.x; Bs[(kbase + 5u) * LDB + r] = wh.y;
        Bs[(kbase + 6u) * LDB + r] = wh.z; Bs[(kbase + 7u) * LDB + r] = wh.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0u; kb < 32u; kb += 8u) {
            simdgroup_half8x8 sa0, sa1;
            simdgroup_load(sa0, &As[(sg_m + 0u) * LDA + kb], LDA);
            simdgroup_load(sa1, &As[(sg_m + 8u) * LDA + kb], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 sbj;
                simdgroup_load(sbj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], sa0, sbj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], sa1, sbj, C[1][j]);
            }
        }
        if (kb8 + 4u < 288u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * y_stride + y_col0;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                float v0 = C[i][j].thread_elements()[0] * (1.0f / 16384.0f);
                float v1 = C[i][j].thread_elements()[1] * (1.0f / 16384.0f);
                *(device ushort2*)(&Y_ptr[row_off + lc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7a-64. High-Throughput 0-ULP Shifted FP16-MMA BF16 GEMM (BM=64, BN=64, TG=256, 3 TGs/core!)
// Used for O-proj and all M>=64 non-splitk dense GEMMs!
// ----------------------------------------------------------------------------
kernel void bf16_gemm_prefill_64x64_f16(
    device const bf8*    X      [[buffer(0)]],
    device const bf8*    W      [[buffer(1)]],
    device ushort*       Y_bf16 [[buffer(2)]],
    device float*        Y_f32  [[buffer(3)]],
    constant GemmParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..255
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..7
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, LDA = 36u, LDB = 70u;
    uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half As[BM * LDA];  // 4.61 KB
    threadgroup half Bs[32u * LDB]; // 4.48 KB -> 9.09 KB total (3 TGs/core!)

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint k8 = p.K >> 3, r = tid >> 2, c4 = tid & 3u, kbase = c4 * 8u;
    const bool am_ok = (m0 + r < p.M), bn_ok = (n0 + r < p.N);
    device const bf8* xp = X + size_t(am_ok ? (m0 + r) : 0u) * k8;
    device const bf8* wp = W + size_t(bn_ok ? (n0 + r) : 0u) * k8;

    for (uint kb8 = 0u; kb8 < k8; kb8 += 4u) {
        threadgroup half* ad = &As[r * LDA + kbase];
        if (am_ok) {
            bf8 xv = xp[kb8 + c4];
            *(threadgroup half4*)(ad + 0) = half4(float4(xv.lo) * 64.0f);
            *(threadgroup half4*)(ad + 4) = half4(float4(xv.hi) * 64.0f);
        } else {
            *(threadgroup half4*)(ad + 0) = half4(0.0h);
            *(threadgroup half4*)(ad + 4) = half4(0.0h);
        }
        half4 wl = half4(0.0h), wh = half4(0.0h);
        if (bn_ok) { bf8 wv = wp[kb8 + c4]; wl = half4(float4(wv.lo) * 64.0f); wh = half4(float4(wv.hi) * 64.0f); }
        Bs[(kbase + 0u) * LDB + r] = wl.x; Bs[(kbase + 1u) * LDB + r] = wl.y;
        Bs[(kbase + 2u) * LDB + r] = wl.z; Bs[(kbase + 3u) * LDB + r] = wl.w;
        Bs[(kbase + 4u) * LDB + r] = wh.x; Bs[(kbase + 5u) * LDB + r] = wh.y;
        Bs[(kbase + 6u) * LDB + r] = wh.z; Bs[(kbase + 7u) * LDB + r] = wh.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kk], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (kb8 + 4u < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * p.N;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint gc = n0 + sg_n + j * 8u + fn;
                if (gc < p.N) {
                    float v0 = C[i][j].thread_elements()[0] * (1.0f / 4096.0f);
                    float v1 = C[i][j].thread_elements()[1] * (1.0f / 4096.0f);
                    if (p.out_is_f32) {
                        Y_f32[row_off + gc + 0u] = v0;
                        if (gc + 1u < p.N) Y_f32[row_off + gc + 1u] = v1;
                    } else if (gc + 1u < p.N) {
                        *(device ushort2*)(&Y_bf16[row_off + gc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
                    } else {
                        Y_bf16[row_off + gc] = f32_to_bf16(v0);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7a. Zero-Cs Exact Shifted FP16-MMA GEMM (BM=32, BN=64, BK=32, TG=128)
// ----------------------------------------------------------------------------
kernel void bf16_gemm_prefill_h16(
    device const bf8*    X      [[buffer(0)]],
    device const bf8*    W      [[buffer(1)]],
    device ushort*       Y_bf16 [[buffer(2)]],
    device float*        Y_f32  [[buffer(3)]],
    constant GemmParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, LDA = 36u, LDB = 70u;
    uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint k8 = p.K >> 3, r0 = tid >> 2, r1 = r0 + 32u, c4 = tid & 3u, kbase = c4 * 8u;
    const bool am_ok = (m0 + r0 < p.M);
    const bool bn0_ok = (n0 + r0 < p.N), bn1_ok = (n0 + r1 < p.N);
    device const bf8* xp0 = X + size_t(am_ok  ? (m0 + r0) : 0u) * k8;
    device const bf8* wp0 = W + size_t(bn0_ok ? (n0 + r0) : 0u) * k8;
    device const bf8* wp1 = W + size_t(bn1_ok ? (n0 + r1) : 0u) * k8;

    for (uint kb8 = 0u; kb8 < k8; kb8 += 4u) {
        threadgroup half* a0d = &As[r0 * LDA + kbase];
        if (am_ok) {
            bf8 xv = xp0[kb8 + c4];
            *(threadgroup half4*)(a0d + 0) = half4(float4(xv.lo) * 64.0f);
            *(threadgroup half4*)(a0d + 4) = half4(float4(xv.hi) * 64.0f);
        } else {
            *(threadgroup half4*)(a0d + 0) = half4(0.0h);
            *(threadgroup half4*)(a0d + 4) = half4(0.0h);
        }
        half4 wl0 = half4(0.0h), wh0 = half4(0.0h), wl1 = half4(0.0h), wh1 = half4(0.0h);
        if (bn0_ok) { bf8 wv = wp0[kb8 + c4]; wl0 = half4(float4(wv.lo) * 64.0f); wh0 = half4(float4(wv.hi) * 64.0f); }
        if (bn1_ok) { bf8 wv = wp1[kb8 + c4]; wl1 = half4(float4(wv.lo) * 64.0f); wh1 = half4(float4(wv.hi) * 64.0f); }
        Bs[(kbase + 0u) * LDB + r0] = wl0.x; Bs[(kbase + 1u) * LDB + r0] = wl0.y;
        Bs[(kbase + 2u) * LDB + r0] = wl0.z; Bs[(kbase + 3u) * LDB + r0] = wl0.w;
        Bs[(kbase + 4u) * LDB + r0] = wh0.x; Bs[(kbase + 5u) * LDB + r0] = wh0.y;
        Bs[(kbase + 6u) * LDB + r0] = wh0.z; Bs[(kbase + 7u) * LDB + r0] = wh0.w;
        Bs[(kbase + 0u) * LDB + r1] = wl1.x; Bs[(kbase + 1u) * LDB + r1] = wl1.y;
        Bs[(kbase + 2u) * LDB + r1] = wl1.z; Bs[(kbase + 3u) * LDB + r1] = wl1.w;
        Bs[(kbase + 4u) * LDB + r1] = wh1.x; Bs[(kbase + 5u) * LDB + r1] = wh1.y;
        Bs[(kbase + 6u) * LDB + r1] = wh1.z; Bs[(kbase + 7u) * LDB + r1] = wh1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kk], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (kb8 + 4u < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * p.N;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint gc = n0 + sg_n + j * 8u + fn;
                if (gc < p.N) {
                    float v0 = C[i][j].thread_elements()[0] * (1.0f / 4096.0f);
                    float v1 = C[i][j].thread_elements()[1] * (1.0f / 4096.0f);
                    if (p.out_is_f32) {
                        Y_f32[row_off + gc + 0u] = v0;
                        if (gc + 1u < p.N) Y_f32[row_off + gc + 1u] = v1;
                    } else if (gc + 1u < p.N) {
                        *(device ushort2*)(&Y_bf16[row_off + gc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
                    } else {
                        Y_bf16[row_off + gc] = f32_to_bf16(v0);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7a-SK. Parallel Split-K Shifted FP16-MMA GEMM (BM=32, BN=64, TG=128)
// ----------------------------------------------------------------------------
struct GemmSkParams {
    uint M, N, K, out_is_f32, sk, k_stride;
};

kernel void bf16_gemm_prefill_h16_splitk(
    device const bf8*       X       [[buffer(0)]],
    device const bf8*       W       [[buffer(1)]],
    device float*           partial [[buffer(2)]], // [sk, M, N] FP32
    constant GemmSkParams&  p       [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],   // x=n_blk, y=m_blk, z=s (0..sk-1)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, LDA = 36u, LDB = 70u;
    uint m0 = tgid.y * BM, n0 = tgid.x * BN, s = tgid.z;
    if (m0 >= p.M || n0 >= p.N) return;

    uint ks8 = (s * p.k_stride) >> 3;
    uint ke  = (s + 1u == p.sk) ? p.K : min(p.K, (s + 1u) * p.k_stride);
    uint ke8 = ke >> 3;

    threadgroup half As[BM * LDA];
    threadgroup half Bs[32u * LDB];

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint k8 = p.K >> 3, r0 = tid >> 2, r1 = r0 + 32u, c4 = tid & 3u, kbase = c4 * 8u;
    const bool am_ok = (m0 + r0 < p.M);
    const bool bn0_ok = (n0 + r0 < p.N), bn1_ok = (n0 + r1 < p.N);
    device const bf8* xp0 = X + size_t(am_ok  ? (m0 + r0) : 0u) * k8;
    device const bf8* wp0 = W + size_t(bn0_ok ? (n0 + r0) : 0u) * k8;
    device const bf8* wp1 = W + size_t(bn1_ok ? (n0 + r1) : 0u) * k8;

    for (uint kb8 = ks8; kb8 < ke8; kb8 += 4u) {
        const bool k_ok = (kb8 + c4 < ke8);
        threadgroup half* a0d = &As[r0 * LDA + kbase];
        if (am_ok && k_ok) {
            bf8 xv = xp0[kb8 + c4];
            *(threadgroup half4*)(a0d + 0) = half4(float4(xv.lo) * 64.0f);
            *(threadgroup half4*)(a0d + 4) = half4(float4(xv.hi) * 64.0f);
        } else {
            *(threadgroup half4*)(a0d + 0) = half4(0.0h);
            *(threadgroup half4*)(a0d + 4) = half4(0.0h);
        }
        half4 wl0 = half4(0.0h), wh0 = half4(0.0h), wl1 = half4(0.0h), wh1 = half4(0.0h);
        if (bn0_ok && k_ok) { bf8 wv = wp0[kb8 + c4]; wl0 = half4(float4(wv.lo) * 64.0f); wh0 = half4(float4(wv.hi) * 64.0f); }
        if (bn1_ok && k_ok) { bf8 wv = wp1[kb8 + c4]; wl1 = half4(float4(wv.lo) * 64.0f); wh1 = half4(float4(wv.hi) * 64.0f); }
        Bs[(kbase + 0u) * LDB + r0] = wl0.x; Bs[(kbase + 1u) * LDB + r0] = wl0.y;
        Bs[(kbase + 2u) * LDB + r0] = wl0.z; Bs[(kbase + 3u) * LDB + r0] = wl0.w;
        Bs[(kbase + 4u) * LDB + r0] = wh0.x; Bs[(kbase + 5u) * LDB + r0] = wh0.y;
        Bs[(kbase + 6u) * LDB + r0] = wh0.z; Bs[(kbase + 7u) * LDB + r0] = wh0.w;
        Bs[(kbase + 0u) * LDB + r1] = wl1.x; Bs[(kbase + 1u) * LDB + r1] = wl1.y;
        Bs[(kbase + 2u) * LDB + r1] = wl1.z; Bs[(kbase + 3u) * LDB + r1] = wl1.w;
        Bs[(kbase + 4u) * LDB + r1] = wh1.x; Bs[(kbase + 5u) * LDB + r1] = wh1.y;
        Bs[(kbase + 6u) * LDB + r1] = wh1.z; Bs[(kbase + 7u) * LDB + r1] = wh1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kk], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, bj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, bj, C[1][j]);
            }
        }
        if (kb8 + 4u < ke8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const size_t slice_base = size_t(s) * size_t(p.M) * size_t(p.N);
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + i * 8u + fm;
        if (gm < p.M) {
            size_t row_off = slice_base + size_t(gm) * p.N;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint gn = n0 + sg_n + j * 8u + fn;
                float v0 = C[i][j].thread_elements()[0] * (1.0f / 4096.0f);
                float v1 = C[i][j].thread_elements()[1] * (1.0f / 4096.0f);
                if (gn + 1u < p.N) {
                    *(device float2*)(partial + row_off + gn) = float2(v0, v1);
                } else if (gn < p.N) {
                    partial[row_off + gn] = v0;
                }
            }
        }
    }
}

kernel void bf16_gemm_splitk_reduce(
    device const float4*   partial [[buffer(0)]],
    device ushort4*        Y_bf16  [[buffer(1)]],
    device float4*         Y_f32   [[buffer(2)]],
    constant GemmSkParams& p       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    size_t mn4 = (size_t(p.M) * size_t(p.N)) >> 2;
    if (size_t(gid) >= mn4) return;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.sk; ++s) {
        acc += partial[size_t(s) * mn4 + gid];
    }
    if (p.out_is_f32) Y_f32[gid]  = acc;
    else              Y_bf16[gid] = ushort4(f32_to_bf16(acc.x), f32_to_bf16(acc.y), f32_to_bf16(acc.z), f32_to_bf16(acc.w));
}

// ----------------------------------------------------------------------------
// 7b. Narrow-N BF16 GEMM (BM=16, BN=32, BK=32, TG=64 -> 64+ TGs saturating all 60 cores!)
// Used for MessageGate down_proj (N=64, K=4608), sinks (N=24), dyn (N=32), router (N=128)!
// ----------------------------------------------------------------------------
kernel void bf16_gemm_prefill_16x32(
    device const bf8*    X      [[buffer(0)]],
    device const bf8*    W      [[buffer(1)]],
    device ushort*       Y_bf16 [[buffer(2)]],
    device float*        Y_f32  [[buffer(3)]],
    constant GemmParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]], // 0..63
    uint  sg   [[simdgroup_index_in_threadgroup]] // 0..1
) {
    constexpr uint BM = 16, BN = 32, LDA = 36, LDB = 36;
    uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup union {
        struct { bfloat As[BM * LDA]; bfloat Bs[32 * LDB]; } ab;
        float Cs[BM * BN];
    } tg;

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_n = sg * 16u;
    const uint k8 = p.K >> 3, r0 = tid >> 2, r1 = r0 + 16u, c4 = tid & 3u, kbase = c4 * 8u;
    const bool am_ok  = (m0 + r0 < p.M);
    const bool bn0_ok = (n0 + r0 < p.N), bn1_ok = (n0 + r1 < p.N);
    device const bf8* xp0 = X + size_t(am_ok  ? (m0 + r0) : 0u) * k8;
    device const bf8* wp0 = W + size_t(bn0_ok ? (n0 + r0) : 0u) * k8;
    device const bf8* wp1 = W + size_t(bn1_ok ? (n0 + r1) : 0u) * k8;

    for (uint kb8 = 0u; kb8 < k8; kb8 += 4u) {
        threadgroup bfloat* a0d = &tg.ab.As[r0 * LDA + kbase];
        if (am_ok) {
            bf8 xv = xp0[kb8 + c4];
            *(threadgroup bfloat4*)(a0d + 0) = xv.lo;
            *(threadgroup bfloat4*)(a0d + 4) = xv.hi;
        } else {
            *(threadgroup bfloat4*)(a0d + 0) = bfloat4(0.0bf);
            *(threadgroup bfloat4*)(a0d + 4) = bfloat4(0.0bf);
        }
        bfloat4 wl0 = bfloat4(0.0bf), wh0 = bfloat4(0.0bf), wl1 = bfloat4(0.0bf), wh1 = bfloat4(0.0bf);
        if (bn0_ok) { bf8 wv = wp0[kb8 + c4]; wl0 = wv.lo; wh0 = wv.hi; }
        if (bn1_ok) { bf8 wv = wp1[kb8 + c4]; wl1 = wv.lo; wh1 = wv.hi; }
        tg.ab.Bs[(kbase + 0u) * LDB + r0] = wl0.x; tg.ab.Bs[(kbase + 1u) * LDB + r0] = wl0.y;
        tg.ab.Bs[(kbase + 2u) * LDB + r0] = wl0.z; tg.ab.Bs[(kbase + 3u) * LDB + r0] = wl0.w;
        tg.ab.Bs[(kbase + 4u) * LDB + r0] = wh0.x; tg.ab.Bs[(kbase + 5u) * LDB + r0] = wh0.y;
        tg.ab.Bs[(kbase + 6u) * LDB + r0] = wh0.z; tg.ab.Bs[(kbase + 7u) * LDB + r0] = wh0.w;
        tg.ab.Bs[(kbase + 0u) * LDB + r1] = wl1.x; tg.ab.Bs[(kbase + 1u) * LDB + r1] = wl1.y;
        tg.ab.Bs[(kbase + 2u) * LDB + r1] = wl1.z; tg.ab.Bs[(kbase + 3u) * LDB + r1] = wl1.w;
        tg.ab.Bs[(kbase + 4u) * LDB + r1] = wh1.x; tg.ab.Bs[(kbase + 5u) * LDB + r1] = wh1.y;
        tg.ab.Bs[(kbase + 6u) * LDB + r1] = wh1.z; tg.ab.Bs[(kbase + 7u) * LDB + r1] = wh1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_bfloat8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &tg.ab.As[0u * LDA + kk], LDA);
            simdgroup_load(a1, &tg.ab.As[8u * LDA + kk], LDA);
            simdgroup_load(b0, &tg.ab.Bs[kk * LDB + (sg_n + 0u)], LDB);
            simdgroup_load(b1, &tg.ab.Bs[kk * LDB + (sg_n + 8u)], LDB);
            simdgroup_multiply_accumulate(C[0][0], a0, b0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], a0, b1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], a1, b0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], a1, b1, C[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            simdgroup_store(C[i][j], &tg.Cs[(i * 8u) * BN + (sg_n + j * 8u)], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 64u) {
        uint gm = m0 + (idx >> 5), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float v = tg.Cs[idx];
            if (p.out_is_f32) Y_f32[size_t(gm) * p.N + gn] = v;
            else              Y_bf16[size_t(gm) * p.N + gn] = f32_to_bf16(v);
        }
    }
}

// ----------------------------------------------------------------------------
// 8. P5b: Zero-Cs Non-Transposed MessageGate Apply + Fused Part-SS for Prefill!
// BM=32, BN=64, BK=64, TG=128 (13.05KB TG = 2 TGs/core, ZERO tg.Cs, ZERO transpose=true,
// outputs part_ss[M, 72] with ZERO extra barriers so rmsnorm reads y_out only ONCE!)
// ----------------------------------------------------------------------------
struct MsgApplyPfParams {
    uint M, D, x_stride_vecs, x_vec_idx, msg_vec_idx;
};

// High-occupancy 8-warp (TG=256) MessageGate Apply: 2x2 accumulators/warp (maxTG=768, ZERO spill!)
kernel void msg_gate_apply_prefill_h16(
    device const float*        x_in     [[buffer(0)]],
    device const float*        msg      [[buffer(1)]],
    device const bf8*          z_in     [[buffer(2)]],
    device const bf8*          forget_w [[buffer(3)]],
    device const bf8*          gain_w   [[buffer(4)]],
    device float*              y_out    [[buffer(5)]],
    constant MsgApplyPfParams& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]], // 0..255
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, LDZ = 68u, LDW = 70u;
    uint m0 = tgid.y * BM, d0 = tgid.x * 64u;

    threadgroup half Zs[BM * LDZ];  // 4.35 KB
    threadgroup half Ws[64u * LDW]; // 8.96 KB -> 13.31 KB (2 TGs/core x 8 warps = 16 warps/core!)

    {
        uint r = tid >> 3, c = tid & 7u;
        threadgroup half* zd = &Zs[r * LDZ + c * 8u];
        if (m0 + r < p.M) {
            bf8 zv = z_in[size_t(m0 + r) * 8u + c];
            *(threadgroup half4*)(zd + 0u) = half4(float4(zv.lo) * 64.0f);
            *(threadgroup half4*)(zd + 4u) = half4(float4(zv.hi) * 64.0f);
        } else {
            *(threadgroup half4*)(zd + 0u) = half4(0.0h);
            *(threadgroup half4*)(zd + 4u) = half4(0.0h);
        }
    }
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint idx = tid + pass * 256u;
        uint r = idx >> 3, c = idx & 7u, kbase = c * 8u;
        bf8 wv = forget_w[size_t(d0 + r) * 8u + c];
        half4 wl = half4(float4(wv.lo) * 64.0f), wh = half4(float4(wv.hi) * 64.0f);
        Ws[(kbase + 0u) * LDW + r] = wl.x; Ws[(kbase + 1u) * LDW + r] = wl.y;
        Ws[(kbase + 2u) * LDW + r] = wl.z; Ws[(kbase + 3u) * LDW + r] = wl.w;
        Ws[(kbase + 4u) * LDW + r] = wh.x; Ws[(kbase + 5u) * LDW + r] = wh.y;
        Ws[(kbase + 6u) * LDW + r] = wh.z; Ws[(kbase + 7u) * LDW + r] = wh.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = (sg >> 2) * 16u, sg_n = (sg & 3u) * 16u;
    simdgroup_float8x8 Cf[2][2], Cg[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    #pragma unroll
    for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 z0, z1, b0, b1;
        simdgroup_load(z0, &Zs[(sg_m + 0u) * LDZ + kk], LDZ);
        simdgroup_load(z1, &Zs[(sg_m + 8u) * LDZ + kk], LDZ);
        simdgroup_load(b0, &Ws[kk * LDW + (sg_n + 0u)], LDW);
        simdgroup_load(b1, &Ws[kk * LDW + (sg_n + 8u)], LDW);
        simdgroup_multiply_accumulate(Cf[0][0], z0, b0, Cf[0][0]);
        simdgroup_multiply_accumulate(Cf[0][1], z0, b1, Cf[0][1]);
        simdgroup_multiply_accumulate(Cf[1][0], z1, b0, Cf[1][0]);
        simdgroup_multiply_accumulate(Cf[1][1], z1, b1, Cf[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint idx = tid + pass * 256u;
        uint r = idx >> 3, c = idx & 7u, kbase = c * 8u;
        bf8 wv = gain_w[size_t(d0 + r) * 8u + c];
        half4 wl = half4(float4(wv.lo) * 64.0f), wh = half4(float4(wv.hi) * 64.0f);
        Ws[(kbase + 0u) * LDW + r] = wl.x; Ws[(kbase + 1u) * LDW + r] = wl.y;
        Ws[(kbase + 2u) * LDW + r] = wl.z; Ws[(kbase + 3u) * LDW + r] = wl.w;
        Ws[(kbase + 4u) * LDW + r] = wh.x; Ws[(kbase + 5u) * LDW + r] = wh.y;
        Ws[(kbase + 6u) * LDW + r] = wh.z; Ws[(kbase + 7u) * LDW + r] = wh.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 z0, z1, b0, b1;
        simdgroup_load(z0, &Zs[(sg_m + 0u) * LDZ + kk], LDZ);
        simdgroup_load(z1, &Zs[(sg_m + 8u) * LDZ + kk], LDZ);
        simdgroup_load(b0, &Ws[kk * LDW + (sg_n + 0u)], LDW);
        simdgroup_load(b1, &Ws[kk * LDW + (sg_n + 8u)], LDW);
        simdgroup_multiply_accumulate(Cg[0][0], z0, b0, Cg[0][0]);
        simdgroup_multiply_accumulate(Cg[0][1], z0, b1, Cg[0][1]);
        simdgroup_multiply_accumulate(Cg[1][0], z1, b0, Cg[1][0]);
        simdgroup_multiply_accumulate(Cg[1][1], z1, b1, Cg[1][1]);
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + i * 8u + fm;
        if (gm < p.M) {
            size_t x_row = (size_t(gm) * p.x_stride_vecs + p.x_vec_idx) * p.D + d0;
            size_t m_row = (size_t(gm) * 4u + p.msg_vec_idx) * p.D + d0;
            size_t y_row = size_t(gm) * p.D + d0;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint c = sg_n + j * 8u + fn;
                float2 xv = *(device const float2*)(x_in + x_row + c);
                float2 mv = *(device const float2*)(msg  + m_row + c);
                float y0 = msg_gate_combine_nofma(Cf[i][j].thread_elements()[0] * (1.0f / 4096.0f), Cg[i][j].thread_elements()[0] * (1.0f / 4096.0f), xv.x, mv.x);
                float y1 = msg_gate_combine_nofma(Cf[i][j].thread_elements()[1] * (1.0f / 4096.0f), Cg[i][j].thread_elements()[1] * (1.0f / 4096.0f), xv.y, mv.y);
                *(device float2*)(y_out + y_row + c) = float2(y0, y1);
            }
        }
    }
}

// Single-Pass Register-Resident TG=576 RMSNorm: reads y_in ONCE, 1 barrier, 0-ULP exact vs rmsnorm_f32_to_bf16!
kernel void rmsnorm_f32_to_bf16_reg576(
    device const float*   y_in    [[buffer(0)]], // [M, 2304] FP32
    device const ushort4* w_in    [[buffer(1)]], // [576] ushort4
    device ushort4*       out     [[buffer(2)]], // [M, 576] ushort4
    constant float&       eps     [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]], // 0..575
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    device const float4* y4 = (device const float4*)(y_in + size_t(m) * 2304u);
    float4 a = y4[tid];
    float s0 = 0.0f;
    s0 = metal::fma(a.x, a.x, s0); s0 = metal::fma(a.y, a.y, s0);
    s0 = metal::fma(a.z, a.z, s0); s0 = metal::fma(a.w, a.w, s0);
    threadgroup float sbuf[18];
    float s = simd_sum(s0);
    if (lane == 0u) sbuf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 18u) ? sbuf[lane] : 0.0f);
    float inv = metal::precise::rsqrt(metal::precise::divide(tot, 2304.0f) + eps);
    float4 v = a * inv;
    ushort4 wb = w_in[tid];
    out[size_t(m) * 576u + tid] = ushort4(
        f32_to_bf16(v.x * bf16_to_f32(wb.x)),
        f32_to_bf16(v.y * bf16_to_f32(wb.y)),
        f32_to_bf16(v.z * bf16_to_f32(wb.z)),
        f32_to_bf16(v.w * bf16_to_f32(wb.w))
    );
}

// ----------------------------------------------------------------------------
// 8b. P5b: 0-ULP Bit-Exact Register-Resident TG=576 Prefill Entry & MsgPrep Kernels!
// Every kernel preserves the EXACT TG=576 (18 sgs x float4) fma+simd_sum reduction
// of unweighted_rmsnorm / rmsnorm_f32_to_bf16 / msg_gate_prep_cat -> LITERAL 0 ULP!
// ----------------------------------------------------------------------------
inline float fma4_ss(float4 v) {
    float s = 0.0f;
    s = metal::fma(v.x, v.x, s);
    s = metal::fma(v.y, v.y, s);
    s = metal::fma(v.z, v.z, s);
    s = metal::fma(v.w, v.w, s);
    return s;
}

inline ushort4 f4_to_bf4_u16(float4 v) {
    return ushort4(f32_to_bf16(v.x), f32_to_bf16(v.y), f32_to_bf16(v.z), f32_to_bf16(v.w));
}

// 0-ULP 1-read 1-barrier unweighted RMSNorm BF16 -> FP32
kernel void unweighted_rmsnorm_bf16_f32_reg576(
    device const ushort4* x_in [[buffer(0)]],
    device float4*        out  [[buffer(1)]],
    constant float&       eps  [[buffer(2)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    ushort4 xb = x_in[size_t(m) * 576u + tid];
    float4 v = float4(bf16_to_f32(xb.x), bf16_to_f32(xb.y), bf16_to_f32(xb.z), bf16_to_f32(xb.w));
    threadgroup float sbuf[18];
    float s = simd_sum(fma4_ss(v));
    if (lane == 0u) sbuf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[lane] : 0.0f), 2304.0f) + eps);
    out[size_t(m) * 576u + tid] = v * inv;
}

// 0-ULP 1-read 1-barrier unweighted RMSNorm FP32 -> FP32
kernel void unweighted_rmsnorm_f32_f32_reg576(
    device const float4* x_in [[buffer(0)]],
    device float4*       out  [[buffer(1)]],
    constant float&      eps  [[buffer(2)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    float4 v = x_in[size_t(m) * 576u + tid];
    threadgroup float sbuf[18];
    float s = simd_sum(fma4_ss(v));
    if (lane == 0u) sbuf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[lane] : 0.0f), 2304.0f) + eps);
    out[size_t(m) * 576u + tid] = v * inv;
}

// 0-ULP Fused Layer-0 Entry (unweighted_rmsnorm -> blocks[0] + rmsnorm_bf16_bf16 -> buf_q_norm)
kernel void attn_lid0_entry_pf_576(
    device const ushort4* h_in   [[buffer(0)]],
    device float4*        blk0   [[buffer(1)]],
    device const ushort4* w_norm [[buffer(2)]],
    device ushort4*       out0   [[buffer(3)]],
    constant float&       eps    [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    ushort4 hb = h_in[size_t(m) * 576u + tid];
    float4 hv = float4(bf16_to_f32(hb.x), bf16_to_f32(hb.y), bf16_to_f32(hb.z), bf16_to_f32(hb.w));
    threadgroup float sbuf[18];
    float ss = simd_sum(fma4_ss(hv));
    if (lane == 0u) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[lane] : 0.0f), 2304.0f) + eps);
    float4 nv = hv * inv;
    blk0[size_t(m) * 576u + tid] = nv;
    ushort4 wb = w_norm[tid];
    out0[size_t(m) * 576u + tid] = ushort4(
        f32_to_bf16(bf16_to_f32(f32_to_bf16(nv.x)) * bf16_to_f32(wb.x)),
        f32_to_bf16(bf16_to_f32(f32_to_bf16(nv.y)) * bf16_to_f32(wb.y)),
        f32_to_bf16(bf16_to_f32(f32_to_bf16(nv.z)) * bf16_to_f32(wb.z)),
        f32_to_bf16(bf16_to_f32(f32_to_bf16(nv.w)) * bf16_to_f32(wb.w))
    );
}

// 0-ULP Fused 3-way Extract + RMSNorm for Full-Attention non-message layers (eliminates 3x extract + 2x launches!)
kernel void rmsnorm_f32_to_bf16_3x_reg576(
    device const float4*  attn_in [[buffer(0)]], // [M, 3, 576] float4
    device const ushort4* w0      [[buffer(1)]],
    device const ushort4* w1      [[buffer(2)]],
    device const ushort4* w2      [[buffer(3)]],
    device ushort4*       out0    [[buffer(4)]], // [M, 576] ushort4
    device ushort4*       out1    [[buffer(5)]],
    device ushort4*       out2    [[buffer(6)]],
    constant float&       eps     [[buffer(7)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    size_t base = size_t(m) * 3u * 576u + tid;
    float4 x0 = attn_in[base + 0u * 576u];
    float4 x1 = attn_in[base + 1u * 576u];
    float4 x2 = attn_in[base + 2u * 576u];
    threadgroup float sbuf[3][18];
    float s0 = simd_sum(fma4_ss(x0));
    float s1 = simd_sum(fma4_ss(x1));
    float s2 = simd_sum(fma4_ss(x2));
    if (lane == 0u) { sbuf[0][sg] = s0; sbuf[1][sg] = s1; sbuf[2][sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv0 = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[0][lane] : 0.0f), 2304.0f) + eps);
    float inv1 = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[1][lane] : 0.0f), 2304.0f) + eps);
    float inv2 = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[2][lane] : 0.0f), 2304.0f) + eps);
    float4 v0 = x0 * inv0, v1 = x1 * inv1, v2 = x2 * inv2;
    ushort4 wb0 = w0[tid], wb1 = w1[tid], wb2 = w2[tid];
    size_t ob = size_t(m) * 576u + tid;
    out0[ob] = ushort4(f32_to_bf16(v0.x * bf16_to_f32(wb0.x)), f32_to_bf16(v0.y * bf16_to_f32(wb0.y)),
                       f32_to_bf16(v0.z * bf16_to_f32(wb0.z)), f32_to_bf16(v0.w * bf16_to_f32(wb0.w)));
    out1[ob] = ushort4(f32_to_bf16(v1.x * bf16_to_f32(wb1.x)), f32_to_bf16(v1.y * bf16_to_f32(wb1.y)),
                       f32_to_bf16(v1.z * bf16_to_f32(wb1.z)), f32_to_bf16(v1.w * bf16_to_f32(wb1.w)));
    out2[ob] = ushort4(f32_to_bf16(v2.x * bf16_to_f32(wb2.x)), f32_to_bf16(v2.y * bf16_to_f32(wb2.y)),
                       f32_to_bf16(v2.z * bf16_to_f32(wb2.z)), f32_to_bf16(v2.w * bf16_to_f32(wb2.w)));
}

// 0-ULP Fused 3x Attention MessageGate Prep -> Planar cat_3x_out[3, M, 1152] ushort4 (1 read, 1 barrier!)
kernel void msg_gate_prep_cat_3x_pf_576(
    device const float4* attn_in    [[buffer(0)]], // [M, Q, 576] float4
    device const float4* messages   [[buffer(1)]], // [M, 4, 576] float4
    device ushort4*      cat_3x_out [[buffer(2)]], // [3, M, 1152] ushort4
    constant uint&       Q          [[buffer(3)]], // 1 or 3
    constant uint&       M_rows     [[buffer(4)]],
    constant float&      eps        [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sbuf[6][18];
    float4 xv[3];
    for (uint j = 0u; j < Q; ++j) {
        xv[j] = attn_in[(size_t(m) * Q + j) * 576u + tid];
        float s = simd_sum(fma4_ss(xv[j]));
        if (lane == 0u) sbuf[j][sg] = s;
    }
    float4 mv[3];
    for (uint g = 0u; g < 3u; ++g) {
        mv[g] = messages[(size_t(m) * 4u + g) * 576u + tid];
        float s = simd_sum(fma4_ss(mv[g]));
        if (lane == 0u) sbuf[3u + g][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invx[3], invm[3];
    for (uint j = 0u; j < Q; ++j) {
        invx[j] = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[j][lane] : 0.0f), 2304.0f) + eps);
    }
    if (Q == 1u) { invx[1] = invx[0]; invx[2] = invx[0]; }
    for (uint g = 0u; g < 3u; ++g) {
        invm[g] = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[3u + g][lane] : 0.0f), 2304.0f) + eps);
    }
    for (uint g = 0u; g < 3u; ++g) {
        uint xj = (Q == 1u) ? 0u : g;
        size_t base = (size_t(g) * size_t(M_rows) + m) * 1152u;
        cat_3x_out[base + tid]        = f4_to_bf4_u16(xv[xj] * invx[g]);
        cat_3x_out[base + 576u + tid] = f4_to_bf4_u16(mv[g]  * invm[g]);
    }
}

// 0-ULP 1-read 1-barrier MLP MessageGate Prep -> cat_out[M, 1152] ushort4
kernel void msg_gate_prep_cat_1x_pf_576(
    device const float4* mlp_in   [[buffer(0)]], // [M, 576] float4
    device const float4* messages [[buffer(1)]], // [M, 4, 576] float4
    device ushort4*      cat_out  [[buffer(2)]], // [M, 1152] ushort4
    constant float&      eps      [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    float4 xv = mlp_in[size_t(m) * 576u + tid];
    float4 mv = messages[(size_t(m) * 4u + 3u) * 576u + tid];
    threadgroup float sbuf[2][18];
    float sx = simd_sum(fma4_ss(xv));
    float sm = simd_sum(fma4_ss(mv));
    if (lane == 0u) { sbuf[0][sg] = sx; sbuf[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invx = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[0][lane] : 0.0f), 2304.0f) + eps);
    float invm = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[1][lane] : 0.0f), 2304.0f) + eps);
    size_t base = size_t(m) * 1152u;
    cat_out[base + tid]        = f4_to_bf4_u16(xv * invx);
    cat_out[base + 576u + tid] = f4_to_bf4_u16(mv * invm);
}

kernel void loop_pass_reset_pf_576(
    device const float*   block2         [[buffer(0)]], // blocks[2, m, :] FP32
    device const ushort4* prelude_h      [[buffer(1)]], // [M, 576] ushort4
    device ushort4*       buf_h          [[buffer(2)]], // [M, 576] ushort4
    device float*         msg_bank_block [[buffer(3)]], // [M, 2304] FP32
    device float*         msg_bank_part  [[buffer(4)]], // [M, 2304] FP32
    constant float&       eps            [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]], // 0..575
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]] // 0..17
) {
    ((device float4*)(msg_bank_block + size_t(m) * 2304u))[tid] =
        ((device const float4*)(block2 + size_t(m) * 2304u))[tid];

    ushort4 hb = buf_h[size_t(m) * 576u + tid];
    float4 hv = float4(bf16_to_f32(hb.x), bf16_to_f32(hb.y), bf16_to_f32(hb.z), bf16_to_f32(hb.w));
    buf_h[size_t(m) * 576u + tid] = prelude_h[size_t(m) * 576u + tid];

    threadgroup float sbuf[18];
    float ss = simd_sum(fma4_ss(hv));
    if (lane == 0u) sbuf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = metal::precise::rsqrt(metal::precise::divide(simd_sum((lane < 18u) ? sbuf[lane] : 0.0f), 2304.0f) + eps);
    ((device float4*)(msg_bank_part + size_t(m) * 2304u))[tid] = hv * inv;
}

// ----------------------------------------------------------------------------
// 8c. P5c: 0-Bit-Exact Register-Cached DepthAttention (DA_K-specialized, 1 DRAM read!)
// Cuts 119x depth_attention from 20.5ms -> ~7.6ms with LITERAL bit_ndiff == 0!
// ----------------------------------------------------------------------------
constant uint DA_K [[function_constant(1)]];

kernel void depth_attention_pf_q1(
    device const float* blocks  [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant DepthAttnParams& p [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float buf[5][9];
    float x0[8], xp[8];
    float x1[8], x2[8], x3[8];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, ap = 0.0f;
    const size_t pb = size_t(m) * 2304u;
    const size_t b0 = (size_t(p.block_start_idx + 0u) * p.block_stride_rows + m) * 2304u;
    const size_t b1 = (size_t(p.block_start_idx + 1u) * p.block_stride_rows + m) * 2304u;
    const size_t b2 = (size_t(p.block_start_idx + 2u) * p.block_stride_rows + m) * 2304u;
    const size_t b3 = (size_t(p.block_start_idx + 3u) * p.block_stride_rows + m) * 2304u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint d = tid + k * 288u;
        float qv = queries[d];
        if (DA_K >= 1u) { float v = blocks[b0 + d]; x0[k] = v; a0 += v * qv; }
        if (DA_K >= 2u) { float v = blocks[b1 + d]; x1[k] = v; a1 += v * qv; }
        if (DA_K >= 3u) { float v = blocks[b2 + d]; x2[k] = v; a2 += v * qv; }
        if (DA_K >= 4u) { float v = blocks[b3 + d]; x3[k] = v; a3 += v * qv; }
        { float v = partial[pb + d]; xp[k] = v; ap += v * qv; }
    }
    if (DA_K >= 1u) { float s = simd_sum(a0); if (lane == 0u) buf[0][sg] = s; }
    if (DA_K >= 2u) { float s = simd_sum(a1); if (lane == 0u) buf[1][sg] = s; }
    if (DA_K >= 3u) { float s = simd_sum(a2); if (lane == 0u) buf[2][sg] = s; }
    if (DA_K >= 4u) { float s = simd_sum(a3); if (lane == 0u) buf[3][sg] = s; }
    { float s = simd_sum(ap); if (lane == 0u) buf[DA_K][sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto r9 = [&](uint idx) {
        float t = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 9u; ++s) t += buf[idx][s];
        return t * p.scale;
    };
    float w0 = -INFINITY, w1 = -INFINITY, w2 = -INFINITY, w3 = -INFINITY;
    if (DA_K >= 1u) w0 = r9(0u);
    if (DA_K >= 2u) w1 = r9(1u);
    if (DA_K >= 3u) w2 = r9(2u);
    if (DA_K >= 4u) w3 = r9(3u);
    float wp = r9(DA_K);
    float mx = wp;
    if (DA_K >= 1u) mx = max(mx, w0);
    if (DA_K >= 2u) mx = max(mx, w1);
    if (DA_K >= 3u) mx = max(mx, w2);
    if (DA_K >= 4u) mx = max(mx, w3);
    float z = 0.0f;
    if (DA_K >= 1u) { w0 = metal::exp(w0 - mx); z += w0; }
    if (DA_K >= 2u) { w1 = metal::exp(w1 - mx); z += w1; }
    if (DA_K >= 3u) { w2 = metal::exp(w2 - mx); z += w2; }
    if (DA_K >= 4u) { w3 = metal::exp(w3 - mx); z += w3; }
    { wp = metal::exp(wp - mx); z += wp; }
    if (DA_K >= 1u) w0 = metal::precise::divide(w0, z);
    if (DA_K >= 2u) w1 = metal::precise::divide(w1, z);
    if (DA_K >= 3u) w2 = metal::precise::divide(w2, z);
    if (DA_K >= 4u) w3 = metal::precise::divide(w3, z);
    wp = metal::precise::divide(wp, z);

    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint d = tid + k * 288u;
        float o = 0.0f;
        if (DA_K >= 1u) o += w0 * x0[k];
        if (DA_K >= 2u) o += w1 * x1[k];
        if (DA_K >= 3u) o += w2 * x2[k];
        if (DA_K >= 4u) o += w3 * x3[k];
        o += wp * xp[k];
        out[pb + d] = o;
    }
}

kernel void depth_attention_pf_q3(
    device const float* blocks  [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant DepthAttnParams& p [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float buf[15][9];
    float x0[8], xp[8], x1[8], x2[8], x3[8];
    float a00=0,a01=0,a02=0, a10=0,a11=0,a12=0, a20=0,a21=0,a22=0, a30=0,a31=0,a32=0, ap0=0,ap1=0,ap2=0;
    const size_t pb = size_t(m) * 2304u;
    const size_t b0 = (size_t(p.block_start_idx + 0u) * p.block_stride_rows + m) * 2304u;
    const size_t b1 = (size_t(p.block_start_idx + 1u) * p.block_stride_rows + m) * 2304u;
    const size_t b2 = (size_t(p.block_start_idx + 2u) * p.block_stride_rows + m) * 2304u;
    const size_t b3 = (size_t(p.block_start_idx + 3u) * p.block_stride_rows + m) * 2304u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint d = tid + k * 288u;
        float q0 = queries[0u*2304u + d], q1 = queries[1u*2304u + d], q2 = queries[2u*2304u + d];
        if (DA_K >= 1u) { float v = blocks[b0 + d]; x0[k] = v; a00 += v*q0; a01 += v*q1; a02 += v*q2; }
        if (DA_K >= 2u) { float v = blocks[b1 + d]; x1[k] = v; a10 += v*q0; a11 += v*q1; a12 += v*q2; }
        if (DA_K >= 3u) { float v = blocks[b2 + d]; x2[k] = v; a20 += v*q0; a21 += v*q1; a22 += v*q2; }
        if (DA_K >= 4u) { float v = blocks[b3 + d]; x3[k] = v; a30 += v*q0; a31 += v*q1; a32 += v*q2; }
        { float v = partial[pb + d]; xp[k] = v; ap0 += v*q0; ap1 += v*q1; ap2 += v*q2; }
    }
    if (DA_K >= 1u) { float s0=simd_sum(a00), s1=simd_sum(a01), s2=simd_sum(a02); if (lane==0u) { buf[0][sg]=s0; buf[1][sg]=s1; buf[2][sg]=s2; } }
    if (DA_K >= 2u) { float s0=simd_sum(a10), s1=simd_sum(a11), s2=simd_sum(a12); if (lane==0u) { buf[3][sg]=s0; buf[4][sg]=s1; buf[5][sg]=s2; } }
    if (DA_K >= 3u) { float s0=simd_sum(a20), s1=simd_sum(a21), s2=simd_sum(a22); if (lane==0u) { buf[6][sg]=s0; buf[7][sg]=s1; buf[8][sg]=s2; } }
    if (DA_K >= 4u) { float s0=simd_sum(a30), s1=simd_sum(a31), s2=simd_sum(a32); if (lane==0u) { buf[9][sg]=s0; buf[10][sg]=s1; buf[11][sg]=s2; } }
    { float s0=simd_sum(ap0), s1=simd_sum(ap1), s2=simd_sum(ap2); if (lane==0u) { buf[DA_K*3u+0u][sg]=s0; buf[DA_K*3u+1u][sg]=s1; buf[DA_K*3u+2u][sg]=s2; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto r9 = [&](uint idx) {
        float t = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 9u; ++s) t += buf[idx][s];
        return t * p.scale;
    };
    float w[15];
    for (uint j = 0u; j < 3u; ++j) {
        float mx = -INFINITY;
        for (uint i = 0u; i <= DA_K; ++i) { float v = r9(i * 3u + j); w[i * 3u + j] = v; mx = max(mx, v); }
        float z = 0.0f;
        for (uint i = 0u; i <= DA_K; ++i) { w[i * 3u + j] = metal::exp(w[i * 3u + j] - mx); z += w[i * 3u + j]; }
        for (uint i = 0u; i <= DA_K; ++i) w[i * 3u + j] = metal::precise::divide(w[i * 3u + j], z);
    }
    const size_t ob = size_t(m) * 3u * 2304u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint d = tid + k * 288u;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            float o = 0.0f;
            if (DA_K >= 1u) o += w[0u*3u+j] * x0[k];
            if (DA_K >= 2u) o += w[1u*3u+j] * x1[k];
            if (DA_K >= 3u) o += w[2u*3u+j] * x2[k];
            if (DA_K >= 4u) o += w[3u*3u+j] * x3[k];
            o += w[DA_K*3u+j] * xp[k];
            out[ob + j * 2304u + d] = o;
        }
    }
}

kernel void depth_attention_pf_q4k1(
    device const float* blocks  [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant DepthAttnParams& p [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float buf[8][9];
    float x0[8], xp[8];
    float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
    const size_t pb = size_t(m) * 2304u;
    const size_t b0 = (size_t(p.block_start_idx) * p.block_stride_rows + m) * 2304u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint d = tid + k * 288u;
        float v0 = blocks[b0 + d], vp = partial[pb + d];
        x0[k] = v0; xp[k] = vp;
        float q0 = queries[0u*2304u + d], q1 = queries[1u*2304u + d], q2 = queries[2u*2304u + d], q3 = queries[3u*2304u + d];
        a00 += v0*q0; a01 += v0*q1; a02 += v0*q2; a03 += v0*q3;
        a10 += vp*q0; a11 += vp*q1; a12 += vp*q2; a13 += vp*q3;
    }
    float s00=simd_sum(a00), s01=simd_sum(a01), s02=simd_sum(a02), s03=simd_sum(a03);
    float s10=simd_sum(a10), s11=simd_sum(a11), s12=simd_sum(a12), s13=simd_sum(a13);
    if (lane == 0u) {
        buf[0][sg]=s00; buf[1][sg]=s01; buf[2][sg]=s02; buf[3][sg]=s03;
        buf[4][sg]=s10; buf[5][sg]=s11; buf[6][sg]=s12; buf[7][sg]=s13;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto r9 = [&](uint idx) {
        float t = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 9u; ++s) t += buf[idx][s];
        return t * p.scale;
    };
    float w00,w10, w01,w11, w02,w12, w03,w13;
    auto sm2 = [&](uint j, thread float& wa, thread float& wb) {
        float t0 = r9(j), t1 = r9(4u + j);
        float mx = max(t0, t1);
        float e0 = metal::exp(t0 - mx), e1 = metal::exp(t1 - mx);
        float z = e0 + e1;
        wa = metal::precise::divide(e0, z);
        wb = metal::precise::divide(e1, z);
    };
    sm2(0u, w00, w10); sm2(1u, w01, w11); sm2(2u, w02, w12); sm2(3u, w03, w13);
    const size_t ob = size_t(m) * 4u * 2304u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint d = tid + k * 288u;
        float v0 = x0[k], vp = xp[k];
        float o0 = 0.0f; o0 += w00 * v0; o0 += w10 * vp; out[ob + 0u*2304u + d] = o0;
        float o1 = 0.0f; o1 += w01 * v0; o1 += w11 * vp; out[ob + 1u*2304u + d] = o1;
        float o2 = 0.0f; o2 += w02 * v0; o2 += w12 * vp; out[ob + 2u*2304u + d] = o2;
        float o3 = 0.0f; o3 += w03 * v0; o3 += w13 * vp; out[ob + 3u*2304u + d] = o3;
    }
}

// ----------------------------------------------------------------------------
// 9. M-Parallel Short Convolutions for Prefill (M > 8)
// ----------------------------------------------------------------------------
inline float sconv_get_x(device const ushort* x_in, device const ushort* conv_state, int idx, uint D, uint d) {
    if (idx < 0) return bf16_to_f32(conv_state[size_t(idx + 3) * D + d]);
    return bf16_to_f32(x_in[size_t(idx) * D + d]);
}

kernel void post_sconv_residual_par(
    device const ushort* x_in       [[buffer(0)]],
    device const ushort* conv_w     [[buffer(1)]],
    device const ushort* conv_state [[buffer(2)]],
    device const ushort* res_bf16   [[buffer(3)]],
    device const float*  res_f32    [[buffer(4)]],
    device float*        out_f32    [[buffer(5)]],
    device ushort*       out_bf16   [[buffer(6)]],
    constant PostSconvParams& p     [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 64u + tid;
    if (d >= p.D) return;
    uint m_start = tgid.y * 32u, m_end = min(m_start + 32u, p.M);
    constexpr float sqrt5 = 2.2360679774997898f;
    ushort4 cw = *(device const ushort4*)(conv_w + d * 4u);
    float w0 = bf16_to_f32(cw.x), w1 = bf16_to_f32(cw.y), w2 = bf16_to_f32(cw.z), w3 = bf16_to_f32(cw.w);
    float s0 = sconv_get_x(x_in, conv_state, int(m_start) - 3, p.D, d);
    float s1 = sconv_get_x(x_in, conv_state, int(m_start) - 2, p.D, d);
    float s2 = sconv_get_x(x_in, conv_state, int(m_start) - 1, p.D, d);
    for (uint m = m_start; m < m_end; ++m) {
        float x  = bf16_to_f32(x_in[size_t(m) * p.D + d]);
        float cv = bf16_to_f32(f32_to_bf16(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x));
        float v  = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
        s0 = s1; s1 = s2; s2 = x;
        if (p.add_residual_bf16) v += bf16_to_f32(res_bf16[size_t(m) * p.D + d]);
        if (p.add_residual_f32)  v += res_f32[size_t(m) * p.D + d];
        if (p.out_is_bf16) out_bf16[size_t(m) * p.D + d] = f32_to_bf16(v);
        else               out_f32[size_t(m) * p.D + d]  = v;
    }
}

// P6c: 0-ULP Bit-Exact Fused Top-8 MoE Reduction + Post-MLP Short Conv + Residual
// Eliminates buf_moe_out (452 MB/chunk DRAM round-trip) + 48 moe_pf_reduce_top8 launches!
// Writes only last 3 rows [M-3..M-1] to out_tail3[0..2] for race-free 13.8 KB tail3 copy.
inline float moe_red_sconv_get(device const float* moe_partial, device const ushort* conv_state, int idx, uint d) {
    if (idx < 0) return bf16_to_f32(conv_state[size_t(idx + 3) * 2304u + d]);
    size_t base = size_t(idx) * 8u;
    float s = moe_partial[(base + 0u) * 2304u + d]
            + moe_partial[(base + 1u) * 2304u + d]
            + moe_partial[(base + 2u) * 2304u + d]
            + moe_partial[(base + 3u) * 2304u + d]
            + moe_partial[(base + 4u) * 2304u + d]
            + moe_partial[(base + 5u) * 2304u + d]
            + moe_partial[(base + 6u) * 2304u + d]
            + moe_partial[(base + 7u) * 2304u + d];
    return bf16_to_f32(f32_to_bf16(s));
}

kernel void post_sconv_moe_reduce_fused_par(
    device const float*  moe_partial [[buffer(0)]],
    device const ushort* conv_w      [[buffer(1)]],
    device const ushort* conv_state  [[buffer(2)]],
    device const float*  res_f32     [[buffer(3)]],
    device ushort*       out_bf16    [[buffer(4)]],
    device ushort*       out_tail3   [[buffer(5)]],
    constant uint&       M           [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 64u + tid;
    uint m_start = tgid.y * 32u, m_end = min(m_start + 32u, M);
    constexpr float sqrt5 = 2.2360679774997898f;
    ushort4 cw = *(device const ushort4*)(conv_w + d * 4u);
    float w0 = bf16_to_f32(cw.x), w1 = bf16_to_f32(cw.y), w2 = bf16_to_f32(cw.z), w3 = bf16_to_f32(cw.w);
    float s0 = moe_red_sconv_get(moe_partial, conv_state, int(m_start) - 3, d);
    float s1 = moe_red_sconv_get(moe_partial, conv_state, int(m_start) - 2, d);
    float s2 = moe_red_sconv_get(moe_partial, conv_state, int(m_start) - 1, d);
    uint tail_start = M - 3u;
    for (uint m = m_start; m < m_end; ++m) {
        size_t base = size_t(m) * 8u;
        float s = moe_partial[(base + 0u) * 2304u + d]
                + moe_partial[(base + 1u) * 2304u + d]
                + moe_partial[(base + 2u) * 2304u + d]
                + moe_partial[(base + 3u) * 2304u + d]
                + moe_partial[(base + 4u) * 2304u + d]
                + moe_partial[(base + 5u) * 2304u + d]
                + moe_partial[(base + 6u) * 2304u + d]
                + moe_partial[(base + 7u) * 2304u + d];
        ushort x_bf = f32_to_bf16(s);
        if (m >= tail_start) out_tail3[size_t(m - tail_start) * 2304u + d] = x_bf;
        float x  = bf16_to_f32(x_bf);
        float cv = bf16_to_f32(f32_to_bf16(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x));
        float v  = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
        s0 = s1; s1 = s2; s2 = x;
        v += res_f32[size_t(m) * 2304u + d];
        out_bf16[size_t(m) * 2304u + d] = f32_to_bf16(v);
    }
}

kernel void fused_kv_sconv_static_par(
    device const ushort* raw_in     [[buffer(0)]],
    device const ushort* conv_w     [[buffer(1)]],
    device const ushort* conv_state [[buffer(2)]],
    device ushort*       kv_cache   [[buffer(3)]],
    constant KvSconvParams& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  d    [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x, m = tgid.y, c = h * 128u + d;
    ushort4 cw = *(device const ushort4*)(conv_w + c * 4u);
    float w0 = bf16_to_f32(cw.x), w1 = bf16_to_f32(cw.y), w2 = bf16_to_f32(cw.z), w3 = bf16_to_f32(cw.w);
    float s0 = sconv_get_x(raw_in, conv_state, int(m) - 3, 1024u, c);
    float s1 = sconv_get_x(raw_in, conv_state, int(m) - 2, 1024u, c);
    float s2 = sconv_get_x(raw_in, conv_state, int(m) - 1, 1024u, c);
    float x  = bf16_to_f32(raw_in[size_t(m) * 1024u + c]);
    constexpr float sqrt5 = 2.2360679774997898f;
    float cv = bf16_to_f32(f32_to_bf16(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x));
    float v  = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, sqrt5)));
    threadgroup float vs[128];
    threadgroup float tg_tot;
    vs[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v0 = vs[lane * 4u + 0u], v1 = vs[lane * 4u + 1u];
        float v2 = vs[lane * 4u + 2u], v3 = vs[lane * 4u + 3u];
        float ss;
        if (p.is_key) {
            ss = sum4_sq_nofma(v0, v1, v2, v3);
        } else {
            ss = 0.0f;
            ss = metal::fma(v0, v0, ss); ss = metal::fma(v1, v1, ss);
            ss = metal::fma(v2, v2, ss); ss = metal::fma(v3, v3, ss);
        }
        float tot_sg = simd_sum(ss);
        if (lane == 0u) tg_tot = tot_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = tg_tot;
    float normed = p.is_key
        ? (v * min(metal::precise::divide(p.threshold, metal::precise::sqrt(tot) + 1e-6f), 1.0f))
        : (v * metal::precise::rsqrt(tot * (1.0f / 128.0f) + p.eps));
    uint pos = p.pos_start + m;
    uint slot = p.is_ring ? (pos & (p.kv_cap - 1u)) : pos;
    kv_cache[(size_t(h) * p.kv_cap + slot) * 128u + d] = f32_to_bf16(normed);
}

kernel void fused_kv_sconv_dynamic_par(
    device const ushort* raw_in     [[buffer(0)]],
    device const ushort* static_w   [[buffer(1)]],
    device const ushort* dyn_w      [[buffer(2)]],
    device const ushort* conv_state [[buffer(3)]],
    device ushort*       kv_cache   [[buffer(4)]],
    constant KvSconvParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  d    [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x, m = tgid.y, c = h * 128u + d;
    float sw0 = bf16_to_f32(static_w[0 * 1024u + c]), sw1 = bf16_to_f32(static_w[1 * 1024u + c]);
    float sw2 = bf16_to_f32(static_w[2 * 1024u + c]), sw3 = bf16_to_f32(static_w[3 * 1024u + c]);
    device const ushort* dw = dyn_w + size_t(m) * 32u + h * 4u;
    float s0 = sconv_get_x(raw_in, conv_state, int(m) - 3, 1024u, c);
    float s1 = sconv_get_x(raw_in, conv_state, int(m) - 2, 1024u, c);
    float s2 = sconv_get_x(raw_in, conv_state, int(m) - 1, 1024u, c);
    float x  = bf16_to_f32(raw_in[size_t(m) * 1024u + c]);
    float cv = dyn_sconv4_nofma(
        sw0 + bf16_to_f32(dw[0]), x,
        sw1 + bf16_to_f32(dw[1]), s2,
        sw2 + bf16_to_f32(dw[2]), s1,
        sw3 + bf16_to_f32(dw[3]), s0);
    float v = bf16_to_f32(f32_to_bf16(metal::precise::divide(cv + x, 3.0f)));
    threadgroup float vs[128];
    threadgroup float tg_tot;
    vs[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v0 = vs[lane * 4u + 0u], v1 = vs[lane * 4u + 1u];
        float v2 = vs[lane * 4u + 2u], v3 = vs[lane * 4u + 3u];
        float ss;
        if (p.is_key) {
            ss = sum4_sq_nofma(v0, v1, v2, v3);
        } else {
            ss = 0.0f;
            ss = metal::fma(v0, v0, ss); ss = metal::fma(v1, v1, ss);
            ss = metal::fma(v2, v2, ss); ss = metal::fma(v3, v3, ss);
        }
        float tot_sg = simd_sum(ss);
        if (lane == 0u) tg_tot = tot_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = tg_tot;
    float normed = p.is_key
        ? (v * min(metal::precise::divide(p.threshold, metal::precise::sqrt(tot) + 1e-6f), 1.0f))
        : (v * metal::precise::rsqrt(tot * (1.0f / 128.0f) + p.eps));
    uint pos = p.pos_start + m;
    uint slot = p.is_ring ? (pos & (p.kv_cap - 1u)) : pos;
    kv_cache[(size_t(h) * p.kv_cap + slot) * 128u + d] = f32_to_bf16(normed);
}

kernel void update_sconv_state_tail3(
    device const ushort* raw_in     [[buffer(0)]],
    device ushort*       conv_state [[buffer(1)]],
    constant uint&       M          [[buffer(2)]],
    constant uint&       D          [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= D) return;
    conv_state[0 * D + d] = raw_in[size_t(M - 3u) * D + d];
    conv_state[1 * D + d] = raw_in[size_t(M - 2u) * D + d];
    conv_state[2 * D + d] = raw_in[size_t(M - 1u) * D + d];
}

// ----------------------------------------------------------------------------
// 10. P5a: Hardware MMA Relative Bias Projection [M*24, 16] @ [16, 1024] -> [M*24, 1024]
// BM=64, BN=64, BK=16, TG=128 (4.74 KB TG mem -> 4 TGs/core = 16 warps/core, 1 barrier, zero transpose!)
// Replaces scalar rel_proj loop (26.6 ms -> ~4.5 ms across 48 visits!)
// ----------------------------------------------------------------------------
kernel void rel_proj_mma_pf(
    device const bf8*  rel_clipped [[buffer(0)]], // [R, 16] BF16 -> [R, 2] bf8
    device const bf8*  rel_proj    [[buffer(1)]], // [16, 1024] BF16 -> [16, 128] bf8
    device ushort*     rel_out     [[buffer(2)]], // [R, 1024] BF16
    constant uint&     R           [[buffer(3)]], // M * 24
    uint2 tgid [[threadgroup_position_in_grid]],  // x = 0..15 (N/64), y = 0..ceil(R/64)-1
    uint  tid  [[thread_index_in_threadgroup]],   // 0..127
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, BN = 64u, LDA = 20u, LDB = 68u;
    uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= R) return;

    threadgroup bfloat As[BM * LDA];  // 2.56 KB
    threadgroup bfloat Bs[16u * LDB]; // 2.18 KB -> 4.74 KB total (4 TGs/core!)

    uint ar = tid >> 1, ac8 = tid & 1u;
    threadgroup bfloat* ad = &As[ar * LDA + ac8 * 8u];
    if (m0 + ar < R) {
        bf8 v = rel_clipped[size_t(m0 + ar) * 2u + ac8];
        *(threadgroup bfloat4*)(ad + 0u) = v.lo;
        *(threadgroup bfloat4*)(ad + 4u) = v.hi;
    } else {
        *(threadgroup bfloat4*)(ad + 0u) = bfloat4(0.0bf);
        *(threadgroup bfloat4*)(ad + 4u) = bfloat4(0.0bf);
    }

    uint br = tid >> 3, bc8 = tid & 7u;
    bf8 w = rel_proj[size_t(br) * 128u + (n0 >> 3) + bc8];
    threadgroup bfloat* bd = &Bs[br * LDB + bc8 * 8u];
    *(threadgroup bfloat4*)(bd + 0u) = w.lo;
    *(threadgroup bfloat4*)(bd + 4u) = w.hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 C[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    #pragma unroll
    for (uint kb = 0u; kb < 16u; kb += 8u) {
        simdgroup_bfloat8x8 sa0, sa1, sa2, sa3;
        simdgroup_load(sa0, &As[(sg_m +  0u) * LDA + kb], LDA);
        simdgroup_load(sa1, &As[(sg_m +  8u) * LDA + kb], LDA);
        simdgroup_load(sa2, &As[(sg_m + 16u) * LDA + kb], LDA);
        simdgroup_load(sa3, &As[(sg_m + 24u) * LDA + kb], LDA);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_bfloat8x8 sbj;
            simdgroup_load(sbj, &Bs[kb * LDB + (sg_n + j * 8u)], LDB);
            simdgroup_multiply_accumulate(C[0][j], sa0, sbj, C[0][j]);
            simdgroup_multiply_accumulate(C[1][j], sa1, sbj, C[1][j]);
            simdgroup_multiply_accumulate(C[2][j], sa2, sbj, C[2][j]);
            simdgroup_multiply_accumulate(C[3][j], sa3, sbj, C[3][j]);
        }
    }

    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < R) {
            size_t row_off = size_t(gr) * 1024u + n0;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                float v0 = C[i][j].thread_elements()[0];
                float v1 = C[i][j].thread_elements()[1];
                *(device ushort2*)(&rel_out[row_off + lc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
            }
        }
    }
}

// ============================================================================
// P9: Pre-Packed Pure-FP16 Looped Core MoE + Packed QKV Scatter (Apple8 17.4 TFLOP/s!)
// 0-ULP Bit-Exact vs NVFP4 sc1/sc3 LUT (pre-shifted *64.0f for MoE, *128.0f for QKV)!
// ============================================================================

// P9a: 0-ULP GPU Bulk Dequant NVFP4 -> Pre-Packed Tiled FP16 [E, 36, k_blks, 32, 64] (h8)
// P9b: GPU Row-Major FP16 [N, K] -> Pre-Packed Tiled [N/64, K/32, 32, 64] (h8)
// Grid: (N/64, K/32, 1), TG: 256
kernel void pack_f16_row_to_tiled_64x32(
    device const h8* W_row  [[buffer(0)]],
    device h8*       W_pk   [[buffer(1)]],
    constant uint&   k_blks [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x=nb, y=kb
    uint  tid  [[thread_index_in_threadgroup]]   // 0..255
) {
    uint nb = tgid.x, kb = tgid.y;
    uint r = tid >> 2, c4 = tid & 3u, kbase = c4 * 8u;
    h8 wv = W_row[(size_t(nb * 64u + r) * size_t(k_blks) + kb) * 4u + c4];
    threadgroup half T[32u * 64u];
    T[(kbase + 0u) * 64u + r] = wv.lo.x; T[(kbase + 1u) * 64u + r] = wv.lo.y;
    T[(kbase + 2u) * 64u + r] = wv.lo.z; T[(kbase + 3u) * 64u + r] = wv.lo.w;
    T[(kbase + 4u) * 64u + r] = wv.hi.x; T[(kbase + 5u) * 64u + r] = wv.hi.y;
    T[(kbase + 6u) * 64u + r] = wv.hi.z; T[(kbase + 7u) * 64u + r] = wv.hi.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    W_pk[(size_t(nb) * size_t(k_blks) + kb) * 256u + tid] =
        h8{*(threadgroup half4*)(&T[tid * 8u + 0u]), *(threadgroup half4*)(&T[tid * 8u + 4u])};
}

// P9c: Pre-Packed Pure-FP16 QKV (+Gate/K/V) Scatter GEMM (Zero-VRAM trim3, TG=128 C[4][4], LDB=68, maxTG=832, 17.66 TFLOP/s!)
kernel void f16_gemm_qkv_scatter_64x64_packed(
    device const h8*             X_q    [[buffer(0)]],
    device const h8*             X_k    [[buffer(1)]],
    device const h8*             X_v    [[buffer(2)]],
    device const h8*             W_pk   [[buffer(3)]], // [128, 72, 32, 64] packed FP16*128
    device ushort*               Y_q    [[buffer(4)]],
    device ushort*               Y_g    [[buffer(5)]],
    device ushort*               Y_k    [[buffer(6)]],
    device ushort*               Y_v    [[buffer(7)]],
    constant QkvScatterPfParams& p      [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],      // 0..127 (4 warps = 2x2!)
    uint  sg   [[simdgroup_index_in_threadgroup]],   // 0..3
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 68u;
    const uint m0 = tgid.y * BM;
    if (m0 >= p.M) return;

    const uint tx = tgid.x;
    device const h8* X_ptr = (tx < 96u) ? X_q : ((tx < 112u) ? X_k : X_v);

    threadgroup half As[BM * LDA];  // 4.61 KB
    threadgroup half Bs[32u * LDB]; // 4.35 KB -> 8.96 KB (3 TGs/core!)

    simdgroup_float8x8 C[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_off0 = ((m0 + (tid >> 2) < p.M) ? (m0 + (tid >> 2)) : 0u) * 288u + (tid & 3u);
    uint x_off1 = ((m0 + (tid >> 2) + 32u < p.M) ? (m0 + (tid >> 2) + 32u) : 0u) * 288u + (tid & 3u);
    uint w_off  = tx * (72u * 256u) + tid;

    for (uint kb = 0u; kb < 72u; ++kb) {
        threadgroup half* ad = &As[(tid >> 2) * LDA + (tid & 3u) * 8u];
        { h8 v = X_ptr[x_off0 + kb * 4u]; *(threadgroup half4*)(ad) = v.lo; *(threadgroup half4*)(ad + 4u) = v.hi; }
        { h8 v = X_ptr[x_off1 + kb * 4u]; *(threadgroup half4*)(ad + 32u * LDA) = v.lo; *(threadgroup half4*)(ad + 32u * LDA + 4u) = v.hi; }
        threadgroup half* bd = &Bs[(tid >> 3) * LDB + (tid & 7u) * 8u];
        { h8 w = W_pk[w_off + kb * 256u]; *(threadgroup half4*)(bd) = w.lo; *(threadgroup half4*)(bd + 4u) = w.hi; }
        { h8 w = W_pk[w_off + kb * 256u + 128u]; *(threadgroup half4*)(bd + 16u * LDB) = w.lo; *(threadgroup half4*)(bd + 16u * LDB + 4u) = w.hi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 sa[4];
            simdgroup_load(sa[0], &As[(sg_m +  0u) * LDA + kk], LDA);
            simdgroup_load(sa[1], &As[(sg_m +  8u) * LDA + kk], LDA);
            simdgroup_load(sa[2], &As[(sg_m + 16u) * LDA + kk], LDA);
            simdgroup_load(sa[3], &As[(sg_m + 24u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 sbj;
                simdgroup_load(sbj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], sa[0], sbj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], sa[1], sbj, C[1][j]);
                simdgroup_multiply_accumulate(C[2][j], sa[2], sbj, C[2][j]);
                simdgroup_multiply_accumulate(C[3][j], sa[3], sbj, C[3][j]);
            }
        }
        if (kb + 1u < 72u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device ushort* Y_ptr;
    uint y_stride, y_col0;
    if (tx < 48u)       { Y_ptr = Y_q; y_stride = 3072u; y_col0 = tx * 64u; }
    else if (tx < 96u)  { Y_ptr = Y_g; y_stride = 3072u; y_col0 = (tx - 48u) * 64u; }
    else if (tx < 112u) { Y_ptr = Y_k; y_stride = 1024u; y_col0 = (tx - 96u) * 64u; }
    else                { Y_ptr = Y_v; y_stride = 1024u; y_col0 = (tx - 112u) * 64u; }
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    for (uint i = 0u; i < 4u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * y_stride + y_col0;
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                float v0 = C[i][j].thread_elements()[0] * (1.0f / 16384.0f);
                float v1 = C[i][j].thread_elements()[1] * (1.0f / 16384.0f);
                *(device ushort2*)(&Y_ptr[row_off + lc]) = ushort2(f32_to_bf16(v0), f32_to_bf16(v1));
            }
        }
    }
}

// P9d: Pre-Packed Pure-FP16 O-Proj GEMM 64x64 & 32x64 (Zero-VRAM Private tiled, TG=128 maxTG=832/1024, saves 339 MB RSS!)
kernel void f16_gemm_o_packed_64x64(
    device const h8*     X    [[buffer(0)]],
    device const h8*     W_pk [[buffer(1)]], // [N/64, K/32, 32, 64] packed FP16*128
    device ushort*       Y    [[buffer(2)]],
    constant GemmParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, LDA = 36u, LDB = 68u;
    const uint m0 = tgid.y * BM; if (m0 >= p.M) return;
    threadgroup half As[BM * LDA]; threadgroup half Bs[32u * LDB];
    simdgroup_float8x8 C[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint k_blks = p.K >> 5, x_stride = p.K >> 3;
    uint x_off0 = ((m0 + (tid >> 2) < p.M) ? (m0 + (tid >> 2)) : 0u) * x_stride + (tid & 3u);
    uint x_off1 = ((m0 + (tid >> 2) + 32u < p.M) ? (m0 + (tid >> 2) + 32u) : 0u) * x_stride + (tid & 3u);
    uint w_off  = tgid.x * (k_blks * 256u) + tid;
    for (uint kb = 0u; kb < k_blks; ++kb) {
        threadgroup half* ad = &As[(tid >> 2) * LDA + (tid & 3u) * 8u];
        { h8 v = X[x_off0 + kb * 4u]; *(threadgroup half4*)(ad) = v.lo; *(threadgroup half4*)(ad + 4u) = v.hi; }
        { h8 v = X[x_off1 + kb * 4u]; *(threadgroup half4*)(ad + 32u * LDA) = v.lo; *(threadgroup half4*)(ad + 32u * LDA + 4u) = v.hi; }
        threadgroup half* bd = &Bs[(tid >> 3) * LDB + (tid & 7u) * 8u];
        { h8 w = W_pk[w_off + kb * 256u]; *(threadgroup half4*)(bd) = w.lo; *(threadgroup half4*)(bd + 4u) = w.hi; }
        { h8 w = W_pk[w_off + kb * 256u + 128u]; *(threadgroup half4*)(bd + 16u * LDB) = w.lo; *(threadgroup half4*)(bd + 16u * LDB + 4u) = w.hi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 sa[4];
            simdgroup_load(sa[0], &As[(sg_m +  0u) * LDA + kk], LDA);
            simdgroup_load(sa[1], &As[(sg_m +  8u) * LDA + kk], LDA);
            simdgroup_load(sa[2], &As[(sg_m + 16u) * LDA + kk], LDA);
            simdgroup_load(sa[3], &As[(sg_m + 24u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 sbj;
                simdgroup_load(sbj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], sa[0], sbj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], sa[1], sbj, C[1][j]);
                simdgroup_multiply_accumulate(C[2][j], sa[2], sbj, C[2][j]);
                simdgroup_multiply_accumulate(C[3][j], sa[3], sbj, C[3][j]);
            }
        }
        if (kb + 1u < k_blks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint n0 = tgid.x * 64u;
    for (uint i = 0u; i < 4u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * p.N + n0;
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                *(device ushort2*)(&Y[row_off + lc]) = ushort2(
                    f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 16384.0f)),
                    f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 16384.0f)));
            }
        }
    }
}

kernel void f16_gemm_o_packed_32x64(
    device const h8*     X    [[buffer(0)]],
    device const h8*     W_pk [[buffer(1)]],
    device ushort*       Y    [[buffer(2)]],
    constant GemmParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, LDA = 36u, LDB = 68u;
    const uint m0 = tgid.y * BM; if (m0 >= p.M) return;
    threadgroup half As[BM * LDA]; threadgroup half Bs[32u * LDB];
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint k_blks = p.K >> 5, x_stride = p.K >> 3;
    uint x_off = ((m0 + (tid >> 2) < p.M) ? (m0 + (tid >> 2)) : 0u) * x_stride + (tid & 3u);
    uint w_off = tgid.x * (k_blks * 256u) + tid;
    for (uint kb = 0u; kb < k_blks; ++kb) {
        threadgroup half* ad = &As[(tid >> 2) * LDA + (tid & 3u) * 8u];
        { h8 v = X[x_off + kb * 4u]; *(threadgroup half4*)(ad) = v.lo; *(threadgroup half4*)(ad + 4u) = v.hi; }
        threadgroup half* bd = &Bs[(tid >> 3) * LDB + (tid & 7u) * 8u];
        { h8 w = W_pk[w_off + kb * 256u]; *(threadgroup half4*)(bd) = w.lo; *(threadgroup half4*)(bd + 4u) = w.hi; }
        { h8 w = W_pk[w_off + kb * 256u + 128u]; *(threadgroup half4*)(bd + 16u * LDB) = w.lo; *(threadgroup half4*)(bd + 16u * LDB + 4u) = w.hi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[(sg_m + 0u) * LDA + kk], LDA);
            simdgroup_load(a1, &As[(sg_m + 8u) * LDA + kk], LDA);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 sbj;
                simdgroup_load(sbj, &Bs[kk * LDB + (sg_n + j * 8u)], LDB);
                simdgroup_multiply_accumulate(C[0][j], a0, sbj, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, sbj, C[1][j]);
            }
        }
        if (kb + 1u < k_blks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint sg_m = (sg >> 1) * 16u, sg_n = (sg & 1u) * 32u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) & 3u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane & 1u) * 2u;
    const uint n0 = tgid.x * 64u;
    for (uint i = 0u; i < 2u; ++i) {
        uint gr = m0 + sg_m + i * 8u + fm;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * p.N + n0;
            for (uint j = 0u; j < 4u; ++j) {
                uint lc = sg_n + j * 8u + fn;
                *(device ushort2*)(&Y[row_off + lc]) = ushort2(
                    f32_to_bf16(C[i][j].thread_elements()[0] * (1.0f / 16384.0f)),
                    f32_to_bf16(C[i][j].thread_elements()[1] * (1.0f / 16384.0f)));
            }
        }
    }
}
