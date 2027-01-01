// Pyroclast GPU kernels for Gemma 4 on RDNA 2, 3 and 4 (wave32): 31B, a dense model, or with -DMOE 26B-A4B, which has experts.
#ifdef MOE
#define ANY_WIDE                                            // experts in bf16 too, see any.h
#endif
#include "gemm.h"
#include "tiles.h"
#ifdef MOE
#define WIDE 2816
#define HEADS 16
#define KV_NEAR 8                                          // heads of keys and values in the layers near, and far
#define KV_FAR 2
#else
#define MIX_SUMS                                           // see mix.h
#define WIDE 5376
#define HEADS 32
#define KV_NEAR 16
#define KV_FAR 4
#endif
// Waves that share a head's numbers, and sets of 8 queries of a group: see gattn.h
#ifndef NEAR_WAVES
#define NEAR_WAVES 8
#define NEAR_SETS 4
#endif
#ifndef FAR_WAVES
#define FAR_WAVES 16
#define FAR_SETS 4
#endif
#define SPANS 16                                           // most of them in a pass, see the end of gattn.h
#include "gattn.h"
#include "sample.h"

#ifdef MOE
#define TURN_LANES 64
#else
#define TURN_LANES 192
#endif
#include "gturn.h"
// Copies `words` 4-byte words per position between two rings of keys and values: before a prompt's chunk and after it.
struct RingArgs { const u8* from; u8* to; i32 fring, tring, pos, words; };
KERNEL WG(256) void p_ring(RingArgs a) {
    const i64 g = a.pos / 4 + (int)gid();                  // values lie in groups of four positions
    const u32* f = (const u32*)a.from + (g % (a.fring / 4)) * a.words * 4;
    u32* to = (u32*)a.to + (g % (a.tring / 4)) * a.words * 4;
#pragma unroll 1
    for (int i = tid() * 4; i < a.words * 4; i += 1024) *(u32x4*)(to + i) = *(const u32x4*)(f + i);
}

#ifndef MOE
#define LANES (WIDE / 32)
#define MIX_ACT gelu
#define MIX_NO_WORDS
#include "mix.h"
// Long prompts, matrices of one format: the same sums in the same order as `mix_pmul`, to the last bit, but as Muse's `pmul_body`: 256 rows and
// eight waves a group, and the next step's numbers are fetched while this one multiplies. `which(wave)`: matrix and first row of
// a wave's 32 rows.
constexpr int ROWS = 256; // of a group
template <int F, class Which, class Out> DEV void one_pmul(const FormatArgs& a, int t0, Which which, Out out) {
    LDS Tile<128, ROWS, 32> m;
    const int l = tid(), wave = same(l >> 5), n = l & 15, lead = mm_lead(l, n), K = a.K, cnt = a.T - t0;
    const int tw = (wave & 1) * 64, rw = (wave >> 1) * 64;
    int row = 0;
    const FormatMat mat = which(wave, row);
    const i64 N = (i64)mat.rows * K, tile = (i64)(row >> 7) * (K >> 5) * 128 + (row & 127), sup = (i64)(row >> 7) * (K >> 8) * 128 + (row & 127);
    Acc<4, 4> acc;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f16x8 v[512 / ROWS]; MixRaw r;
    auto fetch = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 512 / ROWS; ++i) {
            const int q = l + i * ROWS, t = q >> 2, off = (q & 3) * 8;
            v[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) v[i] = *(const f16x8*)(a.x + (i64)(t0 + t) * K + k0 + off);
        }
        mix_load<F, false>(r, mat.w, N, tile + (i64)(k0 >> 5) * 128, sup + (i64)(k0 >> 8) * 128, (u32)(l & 31), 0);
    };
    fetch(0);
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 512 / ROWS; ++i) { const int q = l + i * ROWS; m.x[q & 3][q >> 2] = v[i]; }
        const MixScale b = mix_scale<F>(r);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            f16x2 w[4];
            mix_eight<F, false>(r, b.signs, j >> 1, j & 1, w, FarBook<F>());
            const f32 s = b.a[j >> 1], o = -b.c[j >> 1];
            f16x8 e;
#pragma unroll
            for (int i = 0; i < 4; ++i) { e[i * 2] = (f16)((f32)w[i].x * s + o); e[i * 2 + 1] = (f16)((f32)w[i].y * s + o); }
            m.w[j][l] = e;
        }
        barrier();
        if (k0 + 32 < K) fetch(k0 + 32);
        if (tw < cnt)
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            Operand fb[4];
#if RDNA4
            const int half = (l >> 4) & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) fb[j] = m.w[st * 2 + half][rw + j * 16 + n];
#else
#pragma unroll
            for (int j = 0; j < 4; ++j) { fb[j].lo = m.w[st * 2][rw + j * 16 + n]; fb[j].hi = m.w[st * 2 + 1][rw + j * 16 + n]; }
#endif
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Operand fa;
#if RDNA4
                fa = m.x[st * 2 + half][tw + j * 16 + lead];
#else
                const int at = tw + j * 16 + lead;
                fa.lo = m.x[st * 2][at]; fa.hi = m.x[st * 2 + 1][at];
#endif
#pragma unroll
                for (int i = 0; i < 4; ++i) acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
            }
        }
        barrier();
    }
    out(acc);
}
template <int F> DEV void one_mul(const FormatArgs& a) {
    const int t0 = (a.parts > 1 ? gidy() : gid()) * 128, r0 = (a.parts > 1 ? gid() : gidy()) * ROWS;
    one_pmul<F>(a, t0, [&](int wave, int& row) { int i = 0; row = r0; while (i < 2 && row >= a.m[i].rows) row -= a.m[i++].rows; row += wave * 32; return a.m[i]; }, [&](const Acc<4, 4>& c) {
        const int l = tid(), wave = l >> 5, n = l & 31;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int t = t0 + mm_token((wave & 1) * 64 + j * 16, n, q), r = r0 + (wave >> 1) * 64 + i * 16 + (n & 15);
                    if (t < a.T && r < a.limit) a.y[(i64)t * a.stride + r] = c.c[j][i][q] * a.scale;
                }
    });
}
template <int F> DEV void one_ffn(const FormatArgs& a) {
    const int t0 = (a.parts > 1 ? gidy() : gid()) * 128, r0 = (a.parts > 1 ? gid() : gidy()) * (ROWS / 2);
    one_pmul<F>(a, t0, [&](int wave, int& row) { row = r0 + (wave >> 1) * 32; return a.m[wave & 1]; }, [&](const Acc<4, 4>& c) {
        const int l = tid(), wave = l >> 5, n = l & 31, at = r0 + (wave >> 1) * 32 + (n & 15);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const i64 t = t0 + mm_token((wave & 1) * 64 + j * 16, n, i);
                    if (t < a.T) ((f16*)a.y)[t * a.stride + at + q * 16] = (f16)(MIX_ACT(c.c[j][q][i]) * c.c[j][q + 2][i] * MID);
                }
    });
}
#define ONE_FORMAT(NAME, F) \
    KERNEL WG(256) void p_one_##NAME(FormatArgs a) { one_mul<F>(a); } \
    KERNEL WG(256) void p_ffn_##NAME(FormatArgs a) { one_ffn<F>(a); }
ONE_FORMAT(k4, F_Q4K)
ONE_FORMAT(k5, F_Q5K)
// Tokens from the output matrix, which is the table of words too: rows of the tiles, times the root of their length.
struct WordArgs { FormatMat m; const u32* ids; f32* h; };
KERNEL WG(256) void g_words(WordArgs a) {
    const int t = gid(), l = tid();
    if (l >= LANES) return;
    const int row = a.ids[t];
    const i64 in = row & 127, tile = (i64)(row >> 7) * LANES * 128 + in + (i64)l * 128, sup = (i64)(row >> 7) * (LANES / 8) * 128 + in + (i64)(l >> 3) * 128;
    with_format(a.m.fmt, [&](auto f) {
        constexpr int F = decltype(f)::FMT;
        MixRaw o;
        mix_load<F, false>(o, a.m.w, (i64)a.m.rows * WIDE, tile, sup, 0, 0);
        const MixScale s = mix_scale<F>(o);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            f16x2 w[4];
            mix_eight<F, false>(o, s.signs, e >> 1, e & 1, w, FarBook<F>());
#pragma unroll
            for (int i = 0; i < 8; ++i) a.h[(i64)t * WIDE + l * 32 + e * 8 + i] = (s.a[e >> 1] * (f32)w[i >> 1][i & 1] - s.c[e >> 1]) * 73.32121111929344f;
        }
    });
}
#else
#include "gmoe.h"
#endif
