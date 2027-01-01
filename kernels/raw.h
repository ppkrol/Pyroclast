// Weights in 1.75 to 2.3 bits as llama.cpp's files have them (IQ1_M, IQ2_XXS, IQ2_XS), read as they are: blocks of 256 weights that begin at
// any even address. FORM 0: IQ1_M (56 bytes), 1: IQ2_XXS (66), 2: IQ2_XS (74); in the kernels built with MORE also 3: IQ1_S (50), 4: IQ2_S
// (82), 5: IQ3_XXS (98), 6: IQ3_S (110), 7: Q2_K (84), 8: Q3_K (110), 9: MXFP4 (136), 10: Q1_0 (36: two blocks of 128 signs and a scale each).
// Only whole words at their own addresses are read.
#pragma once
#include "gemv.h"

#ifdef MORE
DEV constexpr int raw_bytes(int form) { return form == 0 ? 56 : form == 1 ? 66 : form == 2 ? 74 : form == 3 ? 50 : form == 4 ? 82 : form == 5 ? 98 : form == 7 ? 84 : form == 9 ? 136 : form == 10 ? 36 : 110; }
#else
DEV constexpr int raw_bytes(int form) { return form == 0 ? 56 : form == 1 ? 66 : 74; }
#endif
template <int N> DEV void raw_words(const u8* p, u32 (&w)[N]) {
    const u64 at = (u64)p;
    const u32* q = (const u32*)(at & ~3ull);
    u32 v[N + 1];
#pragma unroll
    for (int i = 0; i <= N; ++i) v[i] = q[i];
#pragma unroll
    for (int i = 0; i < N; ++i) w[i] = __builtin_amdgcn_alignbyte(v[i + 1], v[i], (u32)at & 3u);
}
DEV u32 even_sign(u32 s) { return s | (__builtin_popcount(s) & 1u) << 7; }   // the eighth sign makes the number of negative weights even
// Weights 32c .. 32c + 31 of the block at p as signed bytes, and what the first and the second 16 are multiplied by; o: what is then taken
// off them (Q2_K alone).
#ifdef MORE
struct Raw { IqBlock g; f32 s[2]; f32 o[2]; };
// Twice the value of four FP4 codes, one per byte of c, as signed bytes.
DEV u32 raw_fp4(u32 c) {
    const u32 s = c & 0x07070707u, v = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s);
    const u32 neg = (c & (s + 0x07070707u)) >> 3 & 0x01010101u;              // not for a zero: its carry would reach the next byte
    return (v ^ ((neg << 8) - neg)) + neg;
}
#else
struct Raw { IqBlock g; f32 s[2]; };
#endif
template <int FORM, bool BIAS = false> DEV Raw raw_block(const u8* p, int c) {
    Raw r;
#ifdef MORE
    r.o[0] = r.o[1] = 0.0f;
    if constexpr (FORM == 10) {
        const u8* q = p + (c >> 2) * 18;
        const u16* bits = (const u16*)(q + 2 + (c & 3) * 4);
        const u32 signs = (u32)bits[0] | (u32)bits[1] << 16;
        // As in iq_bytes, spread four sign bits into four byte selectors. A set bit means +1.
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 one = ((signs >> j * 4 & 15u) * 0x00204081u) & 0x01010101u;
            r.g.w[j] = __builtin_amdgcn_perm(0u, 0x01FFu, one);
        }
        r.s[0] = r.s[1] = (f32)*(const f16*)q;
        return r;
    } else if constexpr (FORM == 9) {
        const u8* q = p + c * 17;
        const u64 at = (u64)(q + 1);
        const u32* a = (const u32*)(at & ~3ull);
        const int more = (at & 3ull) != 0;                                   // the last block may end where the memory does
        u32 v[5];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = a[i];
        v[4] = a[3 + more];
#pragma unroll
        for (int i = 0; i < 4; ++i) { const u32 w = __builtin_amdgcn_alignbyte(v[i + 1], v[i], (u32)at & 3u); r.g.w[i] = raw_fp4(w & 0x0F0F0F0Fu); r.g.w[4 + i] = raw_fp4(w >> 4 & 0x0F0F0F0Fu); }
        r.s[0] = r.s[1] = 0.5f * e8m0(q[0]);
        return r;
    } else if constexpr (FORM == 7 || FORM == 8) {
        // 64 bytes with 2 bits of each weight: four weights per byte, 32 bytes after the first of them the next 128
        u32 w[8];
        raw_words(p + (FORM == 7 ? 16 : 32) + (c >> 2) * 32, w);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.g.w[i] = w[i] >> (c & 3) * 2 & 0x03030303u;
        if constexpr (FORM == 7) {
            const f32 d = (f32) * (const f16*)(p + 80), m = (f32) * (const f16*)(p + 82);
            const u32 sc = *(const u16*)(p + c * 2);
            r.s[0] = d * (f32)(sc & 15u); r.o[0] = m * (f32)(sc >> 4 & 15u);
            r.s[1] = d * (f32)(sc >> 8 & 15u); r.o[1] = m * (f32)(sc >> 12);
        } else {
            u32 h[8];                                                        // the third bits
            raw_words(p, h);
#pragma unroll
            for (int i = 0; i < 8; ++i) r.g.w[i] = ((r.g.w[i] | (h[i] >> c & 0x01010101u) << 2 | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
            const f32 d = (f32) * (const f16*)(p + 108);
            // the scales have 6 bits, less 32: the lower 4 of number j and of j + 8 share a byte, the upper 2 are after them
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = c * 2 + i;
                const u32 lo = (u32)p[96 + (j & 7)] >> (j >> 3) * 4 & 15u, hi = (u32)p[104 + (j & 3)] >> (j >> 2) * 2 & 3u;
                r.s[i] = d * (f32)((i32)(lo | hi << 4) - 32);
            }
        }
        return r;
    }
#endif
    u32x2 idx; u32 sgn = 0;
    if constexpr (FORM == 1) {
        u32 w[2];
        const f32 d = (f32) * (const f16*)p * 0.125f;
        raw_words(p + 2 + c * 8, w);
        idx.x = (w[0] & 255u) | (w[0] << 8 & 0xFF0000u);
        idx.y = (w[0] >> 16 & 255u) | (w[0] >> 8 & 0xFF0000u);
#pragma unroll
        for (int i = 0; i < 4; ++i) sgn |= even_sign(w[1] >> i * 7 & 127u) << i * 8;
        r.s[0] = r.s[1] = d * (f32)(2u * (w[1] >> 28) + 1u);
    } else if constexpr (FORM == 2) {
        u32 w[2];
        const f32 d = (f32) * (const f16*)p * 0.125f;
        const u32 s = p[66 + c];
        raw_words(p + 2 + c * 8, w);
        idx.x = (w[0] & 0x01FF01FFu) + 0x01000100u;
        idx.y = (w[1] & 0x01FF01FFu) + 0x01000100u;
#pragma unroll
        for (int i = 0; i < 4; ++i) sgn |= even_sign(w[i >> 1] >> ((i & 1) * 16 + 9) & 127u) << i * 8;
        r.s[0] = d * (f32)(2u * (s & 15u) + 1u);
        r.s[1] = d * (f32)(2u * (s >> 4) + 1u);
#ifdef MORE
    } else if constexpr (FORM == 3) {
        u32 w[1];
        const f32 d = (f32) * (const f16*)p * 0.125f;
        const u32 h = *(const u16*)(p + 34 + c * 2);                         // three bits for each index, three of scale, whether an eighth is taken off
        raw_words(p + 2 + c * 4, w);
        const u32 at = (GRID2_ONE + (h >> 15) * 2048u) * 0x10001u;
        idx.x = ((w[0] & 255u) | (w[0] << 8 & 0xFF0000u) | (h & 7u) << 8 | (h >> 3 & 7u) << 24) + at;
        idx.y = ((w[0] >> 16 & 255u) | (w[0] >> 8 & 0xFF0000u) | (h >> 6 & 7u) << 8 | (h >> 9 & 7u) << 24) + at;
        r.s[0] = r.s[1] = d * (f32)(2u * (h >> 12 & 7u) + 1u);
    } else if constexpr (FORM == 4) {
        u32 w[1], g[1];
        const f32 d = (f32) * (const f16*)p * 0.125f;
        const u32 h = p[66 + c], s = p[74 + c];
        raw_words(p + 2 + c * 4, w);
        raw_words(p + 34 + c * 4, g);
        idx.x = ((w[0] & 255u) | (w[0] << 8 & 0xFF0000u) | (h & 3u) << 8 | (h >> 2 & 3u) << 24) + 768u * 0x10001u;
        idx.y = ((w[0] >> 16 & 255u) | (w[0] >> 8 & 0xFF0000u) | (h >> 4 & 3u) << 8 | (h >> 6) << 24) + 768u * 0x10001u;
        sgn = g[0];
        r.s[0] = d * (f32)(2u * (s & 15u) + 1u);
        r.s[1] = d * (f32)(2u * (s >> 4) + 1u);
    } else if constexpr (FORM == 5) {
        u32 w[2];
        const f32 d = (f32) * (const f16*)p * 0.25f;
        const u32 g = (u32) * (const u16*)(p + 66 + c * 4) | (u32) * (const u16*)(p + 68 + c * 4) << 16;   // in halves: nothing behind the block is read
        raw_words(p + 2 + c * 8, w);
        idx.x = w[0]; idx.y = w[1];
#pragma unroll
        for (int i = 0; i < 4; ++i) sgn |= even_sign(g >> i * 7 & 127u) << i * 8;
        r.s[0] = r.s[1] = d * (f32)(2u * (g >> 28) + 1u);
    } else if constexpr (FORM == 6) {
        u32 w[2], g[1];
        const f32 d = (f32) * (const f16*)p;
        raw_words(p + 2 + c * 8, w);
        raw_words(p + 74 + c * 4, g);
        idx.x = w[0]; idx.y = w[1]; sgn = g[0];
        r.s[0] = r.s[1] = d * (f32)(2u * ((u32)p[106 + (c >> 1)] >> (c & 1) * 4 & 15u) + 1u);
#endif
    } else {
        // the whole block begins at a multiple of 8 of its matrix, and so do its parts
        const u32 lo = *(const u32*)(p + c * 4), hi = *(const u16*)(p + 32 + c * 2);
        const u32x2 v = *(const u32x2*)(p + 48);
        const u32 u = (v.x >> 12 & 0xFu) | (v.x >> 24 & 0xF0u) | (v.y >> 4 & 0xF00u) | (v.y >> 16 & 0xF000u);
        const u32 s = (c >> 1 & 1 ? (c >> 2 ? v.y : v.x) >> 16 : (c >> 2 ? v.y : v.x)) >> (c & 1) * 6;
        const f32 d = (f32)__builtin_bit_cast(f16, (u16)u) * 0.125f;
        idx.x = ((lo & 255u) | (lo << 8 & 0xFF0000u) | (hi & 15u) << 8 | (hi >> 4 & 15u) << 24) + GRID2_ONE * 0x10001u;
        idx.y = ((lo >> 16 & 255u) | (lo >> 8 & 0xFF0000u) | (hi >> 8 & 15u) << 8 | (hi >> 12 & 15u) << 24) + GRID2_ONE * 0x10001u;
        r.s[0] = d * (f32)(2u * (s & 7u) + 1u);
        r.s[1] = d * (f32)(2u * (s >> 3 & 7u) + 1u);
    }
#ifdef MORE
    if constexpr (FORM == 6) r.g = iq_bytes<1, BIAS>(idx, sgn, (u32)p[66 + c] << 8);
    else if constexpr (FORM < 7) r.g = iq_bytes<FORM == 5 ? 2 : 0, BIAS>(idx, sgn, 0);
#else
    r.g = iq_bytes<FORM == 5 ? 2 : 0, BIAS>(idx, sgn, 0);
#endif
    return r;
}
