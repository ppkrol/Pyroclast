// Pyroclast GPU kernels for the draft model of Gemma 4 (gemma4-assistant), for 31B or with -DMOE for 26B-A4B: four small layers without keys
// and values of their own. The first three look at those of the model's last layer near, the fourth at those of its last layer far. One
// token at a time: what comes out of a guess goes into the next. Nothing here can change a text, only how often a guess is right.
#include "gemm.h"
#include "tiles.h"
#define WIDE 1024
#define VOCAB 262144
#ifdef MOE
#define HEADS 16
#define KV_NEAR 8
#define KV_FAR 2
#else
#define HEADS 32
#define KV_NEAR 16
#define KV_FAR 4
#endif
#define NEAR_WAVES 8
#define NEAR_SETS 1
#define FAR_WAVES 16
#define FAR_SETS 1
#include "gattn.h"
#define TURN_LANES 256
#include "gturn.h"
#define LANES (WIDE / 32)
#define MIX_ACT gelu
#define MIX_NO_WORDS
#define MIX_FEW
#include "mix.h"
#include "sample.h"
#define SIGN_K WIDE
#define SIGN_X f16
#define BIG 32
#include "signs.h"

#ifndef MOE                                                // one for both models
#include "gemmaeyes.h"
#endif

// The token to go on from, and the last key it sees.
struct PutArgs { u32* ids; i32* top; u32 token; i32 last; };
KERNEL WG(1) void g_put(PutArgs a) { a.ids[0] = a.token; a.top[0] = a.last; }

// The word and the state of the model behind the token before it, one after the other: n numbers each, a multiple of 256.
struct EnterArgs { const f32* word; const void* state; f16* x; i32 n, whole; };
KERNEL WG(256) void g_enter(EnterArgs a) {
    const int i = gid() * 256 + tid();
    a.x[i] = (f16)a.word[i];
    a.x[a.n + i] = a.whole ? (f16)((const f32*)a.state)[i] : ((const f16*)a.state)[i];
}

// The words that won their 256 rows, in full.
struct FinalistsArgs { FormatMat m; const u32* best; const f16* x; f32* y; };
KERNEL WG(32) void g_finalists(FinalistsArgs a) {
    const int l = tid(), row = (int)__builtin_amdgcn_readfirstlane(a.best[gid()]);
    const i64 in = row & 127, tile = (i64)(row >> 7) * LANES * 128 + in + (i64)l * 128, sup = (i64)(row >> 7) * (LANES / 8) * 128 + in + (i64)(l >> 3) * 128;
    const f16x8* x = (const f16x8*)(a.x + l * 32);
    with_format(a.m.fmt, [&](auto f) {
        constexpr int F = decltype(f)::FMT;
        MixRaw o;
        mix_load<F, false>(o, a.m.w, (i64)a.m.rows * WIDE, tile, sup, 0, 0);
        const MixScale s = mix_scale<F>(o);
        f32 v = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            f16x2 w[4];
            mix_eight<F, false>(o, s.signs, e >> 1, e & 1, w, FarBook<F>());
            const f16x8 u = x[e];
#pragma unroll
            for (int i = 0; i < 8; ++i) v += (s.a[e >> 1] * (f32)w[i >> 1][i & 1] - s.c[e >> 1]) * (f32)u[i];
        }
        v = lane_sum<32>(v);
        if (l == 0) a.y[gid()] = v;
    });
}
