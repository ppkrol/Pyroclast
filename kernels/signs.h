// A draft model's look at the many rows of an output matrix: first through the signs of the weights alone, then the best of every 256 rows in
// full, and the draw from those. SIGN_K: columns, a multiple of 1024; BIG: how many of them keep 8 bits. Included by nemochonk.cpp and gemmad.cpp.
#pragma once
// The same look through the signs of the weights alone (see src/signs.rs): 1 bit instead of 4, for all but the BIG columns that make
// most of the differences, which are there in 8 bits. The best of every 256 words is then calculated in full.
//   score of a row = f * (sum of +-u) + the BIG columns, where u is the state in steps of `step`: 3 bits, -3.5 to 3.5
#define WORDS (SIGN_K / 32)
#define THOUSANDS (SIGN_K / 1024)
typedef f32 f32x2 __attribute__((ext_vector_type(2)));
struct Look { u32 bits[3][WORDS]; f32 big[BIG]; f32 step, sum; };
struct SignsArgs { const u32* signs; const i8* big; const f32x2* by; const u32* rest; const u32* which; const f32* unit; };   // `rest`: bit = not a BIG column
#ifndef SIGN_X
#define SIGN_X f32                                         // the state's numbers
#endif
struct PlanesArgs { SignsArgs s; const SIGN_X* x; Look* look; };
static_assert(BIG <= WORDS);
DEV f32 sum_of(const f32* v) { f32 s = v[0];
#pragma unroll
    for (int i = 1; i < THOUSANDS; ++i) s += v[i];
    return s;
}
KERNEL WG(WORDS) void d_planes(PlanesArgs a) {
    LDS f32 sq[THOUSANDS]; LDS f32 su[THOUSANDS];
    const int l = tid(), lane = l & 31, wave = l >> 5;
    f32 x[32], s = 0; u32 on[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) x[i] = (f32)a.x[(wave * 32 + i) * 32 + lane];
#pragma unroll
    for (int i = 0; i < 32; ++i) on[i] = a.s.rest[wave * 32 + i];
    const f32 big = l < BIG ? (f32)a.x[a.s.which[l]] * a.s.unit[l] : 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) { x[i] = on[i] >> lane & 1 ? x[i] : 0.0f; s += x[i] * x[i]; }
    s = lane_sum<32>(s);
    if (lane == 0) sq[wave] = s;
    barrier();
    const f32 step = 0.55f * __builtin_sqrtf(sum_of(sq) / (f32)(SIGN_K - BIG)) + 1e-30f, inv = 1.0f / step;
    u32 sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const f32 q = __builtin_floorf(x[i] * inv);
        const u32 u = on[i] >> lane & 1 ? (u32)(i32)((q < -4.0f ? -4.0f : q > 3.0f ? 3.0f : q) + 4.0f) : 0;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const u32 m = __builtin_amdgcn_ballot_w32((u >> p & 1) != 0);
            sum += __builtin_popcount(m) << p;
            if (lane == 0) a.look->bits[p][wave * 32 + i] = m;
        }
    }
    if (lane == 0) su[wave] = (f32)sum;
    barrier();
    if (l < BIG) a.look->big[l] = big;
    if (l == 0) { a.look->step = step; a.look->sum = sum_of(su); }
}
struct alignas(BIG / 8) Bigs { u32 w[BIG / 32]; };            // a lane's share of the BIG columns of a row
struct SiftSignsArgs { SignsArgs s; const Look* look; u32* best; };
KERNEL WG(128) void d_signs(SiftSignsArgs a) {             // 256 rows per group, 4 at a time per wave, 8 lanes per row
    LDS f32 tm[4]; LDS u32 ti[4];
    const int l = tid(), lane = l & 31, sub = lane & 7;
    const u32 r0 = gid() * 256 + (l >> 5) * 64 + (lane >> 3);
    u32x4 b[3][THOUSANDS]; f32 big[BIG / 8];
#pragma unroll
    for (int p = 0; p < 3; ++p)
#pragma unroll
        for (int i = 0; i < THOUSANDS; ++i) b[p][i] = ((const u32x4*)a.look->bits[p])[sub * THOUSANDS + i];
#pragma unroll
    for (int i = 0; i < BIG / 8; ++i) big[i] = a.look->big[sub * (BIG / 8) + i];
    const f32 step = a.look->step, sum = a.look->sum;
    f32 m = -3.4e38f; u32 mi = 0;
#pragma unroll 1
    for (int s0 = 0; s0 < 16; s0 += 4) {
        u32x4 w[4][THOUSANDS]; Bigs c[4]; f32x2 by[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const u32 r = r0 + (s0 + s) * 4;
#pragma unroll
            for (int i = 0; i < THOUSANDS; ++i) w[s][i] = ((const u32x4*)(a.s.signs + (u64)r * WORDS))[sub * THOUSANDS + i];
            c[s] = ((const Bigs*)(a.s.big + (u64)r * BIG))[sub];
            by[s] = a.s.by[r];
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            u32 n[3] = {0, 0, 0};
#pragma unroll
            for (int p = 0; p < 3; ++p)
#pragma unroll
                for (int i = 0; i < THOUSANDS; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) n[p] += __builtin_popcount(w[s][i][j] & b[p][i][j]);
            f32 v = step * by[s].x * (f32)(2 * n[0] + 4 * n[1] + 8 * n[2]);
#pragma unroll
            for (int i = 0; i < BIG / 8; ++i) v += (f32)(i32)(i8)(c[s].w[i >> 2] >> (i & 3) * 8) * big[i];
            v = lane_sum<8>(v) + step * (by[s].y - by[s].x * sum);
            if (v > m) { m = v; mi = r0 + (s0 + s) * 4; }
        }
    }
    auto merge = [&](u32 o, u32 oi) { const f32 f = as_f32(o); if (f > m || (f == m && oi < mi)) { m = f; mi = oi; } };
    merge(xmask<8>(as_u32(m)), xmask<8>(mi)); merge(swap16(as_u32(m)), swap16(mi));
    if (lane == 0) { tm[l >> 5] = m; ti[l >> 5] = mi; }
    barrier();
    if (l != 0) return;
#pragma unroll
    for (int i = 1; i < 4; ++i) if (tm[i] > m) { m = tm[i]; mi = ti[i]; }
    a.best[gid()] = mi;
}
// Which word it is, in one launch: the guess is drawn as the model draws, with the random number it will use there (`u`): what looks alike to both is
// drawn alike. A guess still only counts if it is the model's own draw. inv_temp 0: the best one. Finalists 0 to n - 1, then `own` rare words.
struct DrawFinalArgs { const f32* v; const u32* best; const u32* ids; u32* token; u32* host; i32 n, own; f32 inv_temp, top_p, u; i32 top_k; };
#define FINAL_LIST 256
KERNEL WG(256) void d_draw_final(DrawFinalArgs a) {
    LDS f32 r[8], z8[8], p[FINAL_LIST], v[FINAL_LIST], from[FINAL_LIST];
    LDS u32 id[FINAL_LIST], who[8], count[1];
    const int l = tid(), all = a.n + a.own;
    const f32 it = a.inv_temp > 0 ? a.inv_temp : 1.0f;
    const bool noise = a.inv_temp > 0 && a.top_p >= 1.0f && a.top_k <= 0, best = a.inv_temp <= 0;
    auto score = [&](int i) { return a.v[i < a.n ? i : 4096 + i - a.n]; };
    auto name = [&](int i) { return i < a.n ? a.best[i] : ((const volatile u32*)a.ids)[i - a.n]; };
    auto most = [&](f32 m) {
        m = __builtin_fmaxf(m, as_f32(xmask<1>(as_u32(m)))); m = __builtin_fmaxf(m, as_f32(xmask<2>(as_u32(m)))); m = __builtin_fmaxf(m, as_f32(xmask<4>(as_u32(m))));
        m = __builtin_fmaxf(m, as_f32(xmask<8>(as_u32(m)))); return __builtin_fmaxf(m, as_f32(swap16(as_u32(m))));
    };
    f32 m = -3.4e38f;
#pragma unroll 1
    for (int i = l; i < all; i += 256) m = __builtin_fmaxf(m, score(i));
    m = most(m);
    if ((l & 31) == 0) r[l >> 5] = m;
    if (l == 0) count[0] = 0;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = __builtin_fmaxf(m, r[i]);
    f32 z = 0, key = -3.4e38f, mine = 0;
    u32 tok = 0;
#pragma unroll 1
    for (int i = l; i < all; i += 256) {
        const f32 s = score(i), e = __ocml_exp_f32((s - m) * it);
        z += e;
        if (e < 0.0005f && !noise) continue;
        const u32 t = name(i);
        if (noise) {
            const f32 w = ((f32)rnd(t, 0x9E3779B9u, as_u32(a.u)) + 0.5f) * 2.3283062e-10f;
            const f32 k = s * it - __ocml_log_f32(-__ocml_log1p_f32(w < 0.99999994f ? -w : -0.99999994f));
            if (k > key) { key = k; tok = t; mine = e; }
        } else {
            const u32 at = __atomic_fetch_add(count, 1u, __ATOMIC_RELAXED);
            if (at < FINAL_LIST) { id[at] = t; v[at] = s; p[at] = e; }
        }
    }
    z = lane_sum<32>(z);
    const f32 top = noise ? most(key) : 0;
    const u32 won = noise ? __builtin_amdgcn_ballot_w32(key == top) : 0;
    const int w = l >> 5, first = won ? __builtin_ctz(won) : 0;
    if ((l & 31) == 0) z8[w] = z;
    if (noise && (l & 31) == first) { p[w] = key; who[w] = tok; from[w] = mine; }
    barrier();
    z = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) z += z8[i];
    if (noise) {
        if (l) return;
        int at = 0;
#pragma unroll 1
        for (int i = 1; i < 8; ++i) if (p[i] > p[at]) at = i;
        tok = who[at]; mine = from[at] / z;
    } else {
        const int n = count[0] < FINAL_LIST ? count[0] : FINAL_LIST;
        f32 b = 0, in_all = 0;
        int rank = 0;
        bool in = l < n;
        if (in) {
#pragma unroll 1
            for (int j = 0; j < n; ++j) if (v[j] > v[l] || (v[j] == v[l] && id[j] < id[l])) { b += p[j]; ++rank; }
            in = rank == 0 || (!best && (a.top_k <= 0 || rank < a.top_k) && b < a.top_p * z);
            if (in) in_all = p[l];
        }
        in_all = lane_sum<32>(in_all);
        barrier();
        if ((l & 31) == 0) z8[w] = in_all;
        barrier();
        in_all = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) in_all += z8[i];
        const f32 want = a.u * in_all;
        // exactly one is left: the last whose chances before it do not reach the random number
        const f32 mb = in && b <= want ? b : -1.0f;
        f32 hi = most(mb);
        barrier();
        if ((l & 31) == 0) r[w] = hi;
        barrier();
#pragma unroll
        for (int i = 0; i < 8; ++i) hi = __builtin_fmaxf(hi, r[i]);
        if (mb != hi || mb < 0) return;
        tok = id[l]; mine = best ? p[l] / z : p[l] / in_all;
    }
    *a.token = tok;
    a.host[1] = as_u32(mine);
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.host, tok);
}
