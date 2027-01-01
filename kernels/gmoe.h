// Gemma 4 26B-A4B: a layer's feed-forward is a small dense one beside 8 of 128 experts. Every matrix may have any format of any.h.
// d_*: passes of a few tokens, FP32 throughout; p_*: prompts on the matrix units, inputs as f16.
//
// The middle of the dense feed-forward has 2112 numbers, 66 blocks of 32, which no group shape shares out evenly: its second matrix lies with
// 72, the last 6 empty (MIDP). An expert is its three matrices, down first, in tiles of 256 rows x 64 columns (src/qwen4/any.rs).
#pragma once
#define H WIDE
#define XM 704
#define KX 8
#define EXPERTS 128
#define MIDN 2112
#define MIDP 2304
#define XN ((i64)XM * H)                                     // weights of each of an expert's three matrices
#define GH (H / 8)                                           // threads of a group that goes over the whole width: 11 waves
#define MAIL 16384
DEV AnyM any_gate(const u8* p, int kind) { return {p + any_size(kind >> 10, XN), kind & 31}; }
DEV AnyM any_up(const u8* p, int kind) { return {p + any_size(kind >> 10, XN) + any_size(kind & 31, XN), kind >> 5 & 31}; }
DEV AnyM any_down(const u8* p, int kind) { return {p, kind >> 10}; }

// ================================================================ words, and the way into a layer's second half
// Tokens from the output matrix, which is the table of words too, times the root of their length.
struct WordArgs { const u8* w; const u32* ids; f32* h; i32 fmt, rows; };
KERNEL WG(96) void g_words(WordArgs a) {
    const int t = gid(), b = tid();
    if (b >= H / 32) return;
    any_pick<true>(a.fmt, [&](auto F_) {
        constexpr int F = decltype(F_)::f;
        const i64 row = a.ids[t], n = (i64)a.rows * H, at = row * (H / 32) + b;
        f32* y = a.h + (i64)t * H + b * 32;
        constexpr f32 ROOT = 53.06599665f;
        if constexpr (any_wide(F)) {
            const u16* p = (const u16*)a.w + at * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) y[i] = (F == A_F16 ? (f32)__builtin_bit_cast(f16, p[i]) : as_f32((u32)p[i] << 16)) * ROOT;
        } else {
            const u8* sc = a.w + n / 2; const u8* sup = sc + n / 16; const u8* ext = sup + any_third(F, n);
            const u32x4 low = ((const u32x4*)a.w)[at], up = any_ext<F>(ext + at * any_extra(F));
            const KScale k = any_ks<F>(any_sc<F>(sc, sup, at), ((const f16x2*)sup)[row * (H / 256) + (b >> 3)]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 q = any_q<F>(low, up, i);
#pragma unroll
                for (int j = 0; j < 4; ++j) y[i * 4 + j] = (any_num<F>(q, j) * (i < 4 ? k.a0 : k.a1) - (F == A_Q80 ? 0.0f : i < 4 ? k.c0 : k.c1)) * ROOT;   // Q8_0: any_num has the sign already
            }
        }
    });
}
// Eight numbers at once. One by one between stores the compiler has to wait for each, because it cannot know that nothing overlaps.
struct Eight { f32 v[8]; __attribute__((device, always_inline)) f32 operator[](int i) const { return v[i]; } };
DEV Eight eight(const f32* p) {
    const f32x4 a = ((const f32x4*)p)[0], b = ((const f32x4*)p)[1];
    return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
}
template <class Out> DEV void put8(void* to, i64 at, const f32 (&v)[8]) {
    if constexpr (sizeof(Out) == 4) { f32x4* p = (f32x4*)((f32*)to + at); p[0] = (f32x4){v[0], v[1], v[2], v[3]}; p[1] = (f32x4){v[4], v[5], v[6], v[7]}; }
    else *(f16x8*)((f16*)to + at) = (f16x8){(f16)v[0], (f16)v[1], (f16)v[2], (f16)v[3], (f16)v[4], (f16)v[5], (f16)v[6], (f16)v[7]};
}
// A lane has 8 numbers of the width. The root mean square of all, inverted.
template <class V> DEV f32 whole_norm(f32 (&r)[GH / 32], V v) {
    const int l = tid();
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v(i) * v(i);
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < GH / 32; ++i) s += r[i];
    barrier();
    return rsqrt(s * (1.0f / H) + 1e-6f);
}
// Attention's result joins the stream; from that come the inputs of the dense feed-forward, of the experts, and of the router.
struct SplitArgs { const f32* y; const f32* wy; f32* h; const f32* w1; const f32* w2; const f32* w3; void* x1; void* x2; f32* x3; };
template <class Out> DEV void split(const SplitArgs& a) {
    LDS f32 r[GH / 32];
    const int l = tid(), at = l * 8; const i64 o = (i64)gid() * H + at;
    const Eight wy = eight(a.wy + at), w1 = eight(a.w1 + at), w2 = eight(a.w2 + at), w3 = eight(a.w3 + at), y = eight(a.y + o), was = eight(a.h + o);
    f32 h[8], x1[8], x2[8], x3[8];
    f32 k = whole_norm(r, [&](int i) { return y[i]; });
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = was[i] + y[i] * k * wy[i];
    put8<f32>(a.h, o, h);
    k = whole_norm(r, [&](int i) { return h[i]; });
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const f32 v = h[i] * k;
        x1[i] = v * w1[i]; x2[i] = v * w2[i];
        x3[i] = v * w3[i] * 0.018844458f;                  // 1 / sqrt(H)
    }
    put8<Out>(a.x1, o, x1); put8<Out>(a.x2, o, x2); put8<f32>(a.x3, o, x3);
}
KERNEL WG(GH) void d_split(SplitArgs a) { split<f32>(a); }
KERNEL WG(GH) void p_split(SplitArgs a) { split<f16>(a); }

// ================================================================ matrices of a pass
// 8 rows a group. y: [token][stride].
struct MulArgs { const u8* w; const f32* x; f32* y; i32 rows, stride, fmt, bend; };
template <int T, int LPR, int NW> DEV void mul_any(const MulArgs& a) {
    constexpr int K = LPR * 32 * NW, PER = 32 / LPR;
    const int g = gid() * 8, l = tid();
    const AnyM m = {a.w, a.fmt};
    mulv_any<T, LPR, NW, 8 / PER, false>(a.x, K, m, m, a.rows, g, [&](auto sum) {
        if (l < 8 * T && g + l / T < a.rows) { const f32 v = sum(l / T, l % T); a.y[(l % T) * a.stride + g + l / T] = a.bend ? bend(v) : v; }
    });
}
// gelu(gate x) (up x), and zeros behind it.
struct Ffn1Args { const u8* gate; const u8* up; const f32* x; f32* y; i32 fg, fu; };
template <int T> DEV void dense1(const Ffn1Args& a, int group) {
    const int g = group * 8, l = tid();
    if (g >= MIDN) { if (l < 8 * T) a.y[(l % T) * MIDP + g + l / T] = 0; return; }
    mulv_any<T, 8, 11, 4, true>(a.x, H, {a.gate, a.fg}, {a.up, a.fu}, MIDN, g, [&](auto sum) {
        if (l < 8 * T) { const int r = l / T, t = l % T; a.y[t * MIDP + g + r] = gelu(sum(r, t)) * sum(8 + r, t); }
    });
}
// Between two launches the card runs empty, so what does not wait for each other goes in one, group by group. The numbers are those of the
// launches alone. The three matrices of a layer's attention, their results one after the other in y: [token][rows].
struct QkvArgs { const u8* w[3]; const f32* x; f32* y; i32 k, v, rows, f[3]; };   // k, v: the first row of the keys, and of the values
template <int T> DEV void mul_qkv(const QkvArgs& a) {
    const int g = gid() * 8, l = tid(), i = g < a.k ? 0 : g < a.v ? 1 : 2, first = i == 0 ? 0 : i == 1 ? a.k : a.v, end = i == 0 ? a.k : i == 1 ? a.v : a.rows;
    const AnyM m = {a.w[i], a.f[i]};
    mulv_any<T, 8, 11, 2, false>(a.x, H, m, m, end - first, g - first, [&](auto sum) { if (l < 8 * T) a.y[(l % T) * a.rows + g + l / T] = sum(l / T, l % T); });
}
#define PASS(T)                                                        \
    KERNEL WG(352) void d_mul_2816_t##T(MulArgs a) { mul_any<T, 8, 11>(a); }  \
    KERNEL WG(352) void d_qkv_t##T(QkvArgs a) { mul_qkv<T>(a); }              \
    KERNEL WG(256) void d_mul_4096_t##T(MulArgs a) { mul_any<T, 16, 8>(a); }  \
    KERNEL WG(256) void d_mul_8192_t##T(MulArgs a) { mul_any<T, 32, 8>(a); }
PASS(1) PASS(2) PASS(3) PASS(4) PASS(5)

// ================================================================ experts
// The router's scores, for passes and prompts alike: 8 experts a group, FP32 as in the file.
struct RouterArgs { const f32* w; const f32* x; f32* y; };
DEV void router(const RouterArgs& a, int g, int t) {
    LDS f32 part[GH / 32][8];
    const int e0 = g * 8, l = tid(), at = l * 8;
    f32 x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = a.x[(i64)t * H + at + i];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const f32x4* w = (const f32x4*)(a.w + (i64)(e0 + e) * H + at);
        const f32x4 p = w[0], q = w[1];
        f32 s = p.x * x[0] + p.y * x[1] + p.z * x[2] + p.w * x[3] + q.x * x[4] + q.y * x[5] + q.z * x[6] + q.w * x[7];
        s = lane_sum<32>(s);
        if ((l & 31) == 0) part[l >> 5][e] = s;
    }
    barrier();
    if (l < 8) { f32 s = 0;
#pragma unroll
        for (int i = 0; i < GH / 32; ++i) s += part[i][l];
        a.y[(i64)t * EXPERTS + e0 + l] = s; }
}
KERNEL WG(GH) void g_router(RouterArgs a) { router(a, gid(), gidy()); }
// The same for a prompt, 16 tokens a group: read again for every token, the weights alone took a tenth of the time.
struct PRouterArgs { RouterArgs r; i32 T, pad; };
KERNEL WG(GH) void p_router(PRouterArgs a) {
    constexpr int N = 16;
    LDS f32 part[GH / 32][8][N];
    const int e0 = gid() * 8, t0 = gidy() * N, l = tid(), at = l * 8;
    f32 x[N][8];
#pragma unroll
    for (int t = 0; t < N; ++t) {
        f32x4 u = {0, 0, 0, 0}, v = u;
        if (t0 + t < a.T) { const f32x4* p = (const f32x4*)(a.r.x + (i64)(t0 + t) * H + at); u = p[0]; v = p[1]; }
#pragma unroll
        for (int i = 0; i < 4; ++i) { x[t][i] = u[i]; x[t][i + 4] = v[i]; }
    }
#pragma unroll 1
    for (int e = 0; e < 8; ++e) {
        const f32x4* w = (const f32x4*)(a.r.w + (i64)(e0 + e) * H + at);
        const f32x4 p = w[0], q = w[1];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            f32 s = p.x * x[t][0] + p.y * x[t][1] + p.z * x[t][2] + p.w * x[t][3] + q.x * x[t][4] + q.y * x[t][5] + q.z * x[t][6] + q.w * x[t][7];
            s = lane_sum<32>(s);
            if ((l & 31) == 0) part[l >> 5][e][t] = s;
        }
    }
    barrier();
    if (l >= 8 * N) return;
    const int e = l / N, t = l % N;
    if (t0 + t >= a.T) return;
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < GH / 32; ++i) s += part[i][e][t];
    a.r.y[(i64)(t0 + t) * EXPERTS + e0 + e] = s;
}
// The router and the first half of the dense feed-forward.
struct SideArgs { RouterArgs r; Ffn1Args d; };
template <int T> DEV void side(const SideArgs& a) {
    const int g = gid();
    if (g < T * (EXPERTS / 8)) router(a.r, g % (EXPERTS / 8), g / (EXPERTS / 8));
    else dense1<T>(a.d, g - T * (EXPERTS / 8));
}
// The best 8 of 128; ties go to the lower number. Their weights are their shares of the chances among the 8, times each one's own factor.
DEV void topk8(const f32* logits, const f32* scale, u32* ids, f32* wts) {
    const int lane = tid() & 31;
    f32 key[EXPERTS / 32];
#pragma unroll
    for (int j = 0; j < EXPERTS / 32; ++j) key[j] = logits[lane + j * 32];
    f32 top = 0, sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bk = key[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < EXPERTS / 32; ++j) if (key[j] > bk) { bk = key[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi) { const f32 o = as_f32(ok); if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; } };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi));
        merge(swap16(as_u32(bk)), swap16(bi));
        if (k == 0) top = bk;
        ids[k] = bi;
        wts[k] = __ocml_exp_f32(bk - top);
        sum += wts[k];
        if ((bi & 31) == (u32)lane) key[bi >> 5] = -__builtin_inff();
    }
    const f32 inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < KX; ++k) wts[k] = wts[k] * inv * scale[ids[k]];
}
struct Mail { volatile u32 seq; u32 n_cold; u32 batch; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; f32 x[H]; };
struct Route { u32 n_cold; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; };
static_assert(sizeof(Mail) <= MAIL);
// Picks the experts, looks each one up in the table of those in VRAM, and mails the CPU its share.
struct RouteArgs { const f32* logits; const f32* scale; const f32* x; const i32* table; Route* route; u8* mail; u32 seq, batch; };
DEV void route(const RouteArgs& a, int t) {                // by the first wave of a group
    const int lane = tid();
    if (lane >= 32) return;
    const f32* x = a.x + t * H;
    Mail* mail = (Mail*)(a.mail + t * MAIL);
    Route* route = a.route + t;
    u32 ids[KX]; f32 wts[KX];
    topk8(a.logits + t * EXPERTS, a.scale, ids, wts);
    u32 cold = 0;
    i32 slots[KX];
#pragma unroll
    for (int k = 0; k < KX; ++k) { slots[k] = a.table[ids[k]]; cold += slots[k] < 0; }
    if (cold)
#pragma unroll 1
        for (int b = 0; b < H / 256; ++b) {
            const f32x4 v = ((const f32x4*)(x + b * 256 + lane * 8))[0], w = ((const f32x4*)(x + b * 256 + lane * 8))[1];
#pragma unroll
            for (int j = 0; j < 4; ++j) { mail->x[b * 256 + lane * 8 + j] = v[j]; mail->x[b * 256 + lane * 8 + 4 + j] = w[j]; }
        }
    if (lane < KX) {
        u32 id = 0; f32 wt = 0; i32 sl = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (k == lane) { id = ids[k]; wt = wts[k]; sl = slots[k]; }
        route->ids[lane] = mail->ids[lane] = id;
        route->wts[lane] = mail->wts[lane] = wt;
        route->slots[lane] = mail->slots[lane] = sl;
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = a.batch; }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}
KERNEL WG(32) void d_route(RouteArgs a) { route(a, gid()); }
// The experts in VRAM: expert e = token * 8 + rank. The table's numbers count slots of `slot` bytes.
struct FfnArgs { const u8* arena; const Route* route; const f32* x; f32* y; u32 slot; i32 kind; };
#define X1_GROUPS (XM / 32)
#define X2_GROUPS (H / 64)
// OWN: which expert it is, each group finds out by itself, as `route` does beside it. For one token that costs less than a launch to wait
// for (+2 %), for several more (-1 %).
template <bool OWN> DEV void ffn1(const FfnArgs& a, const RouteArgs& r, int g) {
    const int l = tid(), e = g / X1_GROUPS, q = g % X1_GROUPS, t = e / KX;
    i32 slot;
    if constexpr (OWN) {
        u32 ids[KX], id = 0; f32 wts[KX];
        topk8(r.logits + t * EXPERTS, r.scale, ids, wts);
#pragma unroll
        for (int k = 0; k < KX; ++k) if (k == e % KX) id = ids[k];
        slot = r.table[__builtin_amdgcn_readfirstlane(id)];
    } else slot = a.route[t].slots[e % KX];
    if (slot < 0) return;
    const u8* p = a.arena + (u64)slot * a.slot;
    tile_any<H, 11, XN, true>(any_gate(p, a.kind), any_up(p, a.kind), a.x + t * H, q * 32, [&](auto sum) { if (l < 32) a.y[e * XM + q * 32 + l] = gelu(sum(l)) * sum(32 + l); });
}
// Beside it with OWN the choice for all that follows, one group per token, and always the second half of the dense feed-forward, whose rows have fewer columns: two of the 11 waves have nothing to do there.
struct HalfArgs { FfnArgs e; RouteArgs r; const u8* w; const f32* x; f32* y; i32 fmt, pad; };
template <int T, bool OWN = false> DEV void half(const HalfArgs& a) {
    const int n = T * KX * X1_GROUPS, i = (int)gid() - (OWN ? T : 0), g = (i - n) * 8, l = tid();
    if constexpr (OWN) if (i < 0) { route(a.r, gid()); return; }
    if (g < 0) { ffn1<OWN>(a.e, a.r, i); return; }
    if (l >= MIDP / 8) return;
    const AnyM m = {a.w, a.fmt};
    mulv_any<T, 8, MIDP / 256, 2, false>(a.x, MIDP, m, m, H, g, [&](auto sum) { if (l < 8 * T) a.y[(l % T) * H + g + l / T] = sum(l / T, l % T); });
}
#define PASS2(T)                                                        \
    KERNEL WG(352) void d_side_t##T(SideArgs a) { side<T>(a); }         \
    KERNEL WG(352) void d_half_t##T(HalfArgs a) { half<T>(a); }
PASS2(1) PASS2(2) PASS2(3) PASS2(4) PASS2(5)
KERNEL WG(352) void d_half_own(HalfArgs a) { half<1, true>(a); }
KERNEL WG(352) void d_ffn2(FfnArgs a) {
    const int g = gid(), l = tid(), e = g / X2_GROUPS, q = g % X2_GROUPS;
    const i32 slot = a.route[e / KX].slots[e % KX];
    if (slot < 0) return;
    const AnyM down = any_down(a.arena + (u64)slot * a.slot, a.kind);
    tile_any<XM, 11, XN, false>(down, down, a.x + e * XM, q * 64, [&](auto sum) { if (l < 64) a.y[(i64)e * H + q * 64 + l] = sum(l); });
}
// Ends a layer: the dense part and the sum of the experts, each normed and weighed, together once more, join the stream; x: the input of what
// comes next. The CPU's sum is waited for here. Nothing else in the pipeline ever waits for the host.
struct CloseArgs {
    const Route* route; const f32* part; const volatile u32* flag; const f32* cpu;       // a pass's experts
    const f32* wts; const u8* on;                                                        // a prompt's
    const f32* dense; const f32* w1; const f32* w2; const f32* wy; f32* h; const f32* wx; void* x; u32 seq; f32 scale;
};
template <class Out> DEV void close(const CloseArgs& a) {
    constexpr bool PASS = sizeof(Out) == 4;
    LDS f32 r[GH / 32];
    const int l = tid(), t = gid(), at = l * 8; const i64 o = (i64)t * H + at;
    f32 e[8], w[KX]; bool on[KX], cold = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) e[i] = 0;
    if constexpr (PASS) {
        const Route* route = a.route + t;
        cold = route->n_cold != 0 && a.flag;
        if (cold) {
            if (l == 0) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
            barrier();
        }
#pragma unroll
        for (int k = 0; k < KX; ++k) { on[k] = route->slots[k] >= 0; w[k] = route->wts[k]; }
    } else {
#pragma unroll
        for (int k = 0; k < KX; ++k) { on[k] = a.on[(i64)t * KX + k] != 0; w[k] = a.wts[(i64)t * KX + k]; cold |= !on[k]; }
        cold = cold && a.cpu;
    }
    if (cold)
#pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = a.cpu[o + i];
#pragma unroll
    for (int k = 0; k < KX; ++k) if (on[k]) {
        const f32x4* q = (const f32x4*)(a.part + ((i64)t * KX + k) * H + at);
        const f32x4 u = q[0], v = q[1];
#pragma unroll
        for (int i = 0; i < 4; ++i) { e[i] += w[k] * u[i]; e[i + 4] += w[k] * v[i]; }
    }
    f32 d[8], h[8], x[8];
    const Eight w1 = eight(a.w1 + at), w2 = eight(a.w2 + at), wy = eight(a.wy + at), wx = eight(a.wx + at), dense = eight(a.dense + o), was = eight(a.h + o);
#pragma unroll
    for (int i = 0; i < 8; ++i) { d[i] = dense[i]; h[i] = was[i]; }
    const f32 kd = whole_norm(r, [&](int i) { return d[i]; }), ke = whole_norm(r, [&](int i) { return e[i]; });
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = d[i] * kd * w1[i] + e[i] * ke * w2[i];
    f32 k = whole_norm(r, [&](int i) { return d[i]; });
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = (h[i] + d[i] * k * wy[i]) * a.scale;
    put8<f32>(a.h, o, h);
    k = whole_norm(r, [&](int i) { return h[i]; });
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = h[i] * k * wx[i];
    put8<Out>(a.x, o, x);
}
KERNEL WG(GH) void d_close(CloseArgs a) { close<f32>(a); }
KERNEL WG(GH) void p_close(CloseArgs a) { close<f16>(a); }
// The stream's norm alone: the input of the output matrix, or of the first layer.
struct EnterArgs { const f32* h; const f32* wx; void* x; };
template <class Out> DEV void enter(const EnterArgs& a) {
    LDS f32 r[GH / 32];
    const int at = tid() * 8; const i64 o = (i64)gid() * H + at;
    const Eight h = eight(a.h + o), wx = eight(a.wx + at);
    f32 x[8];
    const f32 k = whole_norm(r, [&](int i) { return h[i]; });
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = h[i] * k * wx[i];
    put8<Out>(a.x, o, x);
}
KERNEL WG(GH) void d_enter(EnterArgs a) { enter<f32>(a); }
KERNEL WG(GH) void p_enter(EnterArgs a) { enter<f16>(a); }

// ================================================================ prompts
struct PMulArgs { const u8* w; const f16* x; f32* y; i32 T, K, N, stride, fmt, rows; };   // rows: the groups go along the rows first
KERNEL WG(128) void p_mul(PMulArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 128;
    Acc<4, 4> c;
    gemm<ANYT, 2, 2, 4, 4, 32>(m, a.w, 0, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c, 0, AnyRows<false, false>{{a.w, a.fmt}, {}, a.N, a.K, r0});
    gemm_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v; });
}
// The same with twice the rows and columns at a time: a fifth faster for the attention's output, whose rows are 4096 or 8192 long, not for shorter ones.
KERNEL WG(256) void p_mul_wide(PMulArgs a) {
    LDS Tile<128, 256, 64> m;
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 256;
    Acc<4, 4> c;
    gemm<ANYT, 2, 4, 4, 4, 64>(m, a.w, 0, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c, 0, AnyRows<false, false>{{a.w, a.fmt}, {}, a.N, a.K, r0});
    gemm_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v; });
}
// gelu(gate) * up of the results of a wave, whose four blocks of rows are gate, gate, up, up. store(token in tile, row, value).
template <class Store> DEV void pair_out(const Acc<4, 4>& c, Store store) {
    const int n = tid() & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) store(mm_token(c.t0 + j * 16, n, q), c.n0 / 2 + i * 16 + (n & 15), gelu(c.c[j][i][q]) * c.c[j][i + 2][q]);
}
// The dense part's first half; the zeros behind it are written once and stay. y: [token][MIDP].
struct PDenseArgs { const u8* gate; const u8* up; const f16* x; f16* y; i32 T, fg, fu, pad; };
KERNEL WG(128) void p_dense1(PDenseArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gidy() * 128, g = gid();
    if (g * 64 >= MIDN) {                                  // the last group writes the zeros
#pragma unroll 1
        for (int i = tid(); i < 128 * (MIDP - MIDN); i += 128) { const int t = t0 + i / (MIDP - MIDN); if (t < a.T) a.y[(i64)t * MIDP + MIDN + i % (MIDP - MIDN)] = (f16)0; }
        return;
    }
    Acc<4, 4> c;
    gemm<ANYT, 2, 2, 4, 4, 32>(m, a.gate, 0, H, g * 128, 2 * MIDN, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * H; }, c, 0, AnyRows<true, false>{{a.gate, a.fg}, {a.up, a.fu}, MIDN, H, g * 64});
    pair_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * MIDP + g * 64 + r] = (f16)v; });
}
struct PRouteArgs { const f32* logits; const f32* scale; u32* ids; f32* wts; };
KERNEL WG(32) void p_route(PRouteArgs a) {
    const int t = gid(), lane = tid();
    u32 ids[KX]; f32 wts[KX];
    topk8(a.logits + (i64)t * EXPERTS, a.scale, ids, wts);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < KX; ++k) { a.ids[(i64)t * KX + k] = ids[k]; a.wts[(i64)t * KX + k] = wts[k]; }
}
// Up to 128 tokens of one expert per group. task = token * 8 + rank.
struct Group { const u8* expert; u32 off; u32 cnt; };
struct ExpertArgs { const Group* groups; const u32* tasks; const f16* x; f16* inter; f32* part; i32 kind; };
KERNEL WG(256) void p_expert1(ExpertArgs a) {
    LDS Tile<128, 256, 64> m;
    LDS u32 token[128];                                    // looked up once, not again for every piece of the rows
    const Group g = a.groups[gidy()];
    const int y = gid();
    Acc<4, 4> c;
    if (tid() < g.cnt) token[tid()] = a.tasks[g.off + tid()] / KX;
    barrier();
    gemm<ANYT, 2, 4, 4, 4, 64, true>(m, g.expert, 0, H, y * 256, 2 * XM, g.cnt, [&](int t) { return a.x + (i64)token[t] * H; }, c, 0, AnyRows<true, true>{any_gate(g.expert, a.kind), any_up(g.expert, a.kind), XM, H, y * 128});
    pair_out(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt && y * 128 + r < XM) a.inter[(i64)(g.off + t) * XM + y * 128 + r] = (f16)v; });
}
KERNEL WG(256) void p_expert2(ExpertArgs a) {
    LDS Tile<128, 256, 64> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
    gemm<ANYT, 2, 4, 4, 4, 64, true>(m, g.expert, 0, XM, r0, H, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * XM; }, c, 0, AnyRows<false, true>{any_down(g.expert, a.kind), {}, H, XM, r0});
    gemm_out(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * H + r0 + r] = v; });
}
