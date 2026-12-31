// Gemma 4's attention, for both models, both kinds of layers, for writing and for prompts.
// The layers near see the last 1024 tokens; each head of keys serves 2 heads of queries, all of 256 numbers. The layers far see everything;
// there a head of keys serves 8, of 512 numbers. A matrix operand has room for 8 queries, each in two parts, so that nothing of its FP32
// numbers is lost. Such a set is 4 tokens with 2 heads near, or a token with 8 heads far; a group works on SETS of them with the same keys.
//
// y: [token][QKV], rows in the order queries, keys, values; the queries are made ready where they are. Keys and values are kept as f16, by position modulo `ring`:
// k [slot][key head][D], v [slot / 4][key head][D][slot % 4].
//
// Every row has its own first and last key, and keys outside add exactly nothing. In passes the keys are cut at multiples of `unit`, wherever
// the pass begins: a token's result has the same bits whatever else is in its pass.
//
// That takes care at a token's last key: a matrix unit adds up the products of columns 2 i and 2 i + 1 together, and zero times a number rounds the
// other product of the pair differently from zero times zero. So where a later key could stand beside its last one, each token gets values of
// its own, with zeros for all later ones. A pair of zeros changes nothing. At its first key the neighbour is always the same one.
#pragma once
#include "tiles.h"
struct AttnArgs {
    f32* y; const f32* wq; const f32* wk; const double* turns; f16* k; f16* v; f32* part; f32* dots; f16* x;
    const i32* tops;                                       // the last key each token sees, or 0 where that is the token itself
    u8* old; i64 step;                                     // blocks of 4096 positions, `step` bytes apart, that are not in the ring: all before `first`
    i64 kstep, vstep;                                      // from one block to the next within the ring
    i32 pos, window, ring, T, unit, u0, parts, first;      // unit: 0 for prompts, whose keys are cut into `parts` for each group of tokens
};
#define BLOCK_POS 4096
// The layers far can keep their keys and values in fewer bits (--kv): kvq.h has the codes. The heads have 512 numbers there.
#define HD 512
#define KEYH KV_FAR
#include "kvq.h"
#ifndef PROMPT_SETS
#define PROMPT_SETS 3                                      // with 4 it does not fit into the registers
#endif
template <bool FAR> struct Kind;
template <> struct Kind<false> { static constexpr int D = 256, KV = KV_NEAR, PER = HEADS / KV_NEAR, WAVES = NEAR_WAVES, SETS = NEAR_SETS; };
template <> struct Kind<true> { static constexpr int D = 512, KV = KV_FAR, PER = HEADS / KV_FAR, WAVES = FAR_WAVES, SETS = FAR_SETS; };
struct FarPrompt : Kind<true> { static constexpr int SETS = PROMPT_SETS; };  // see `attend`
template <class K> constexpr int SET_TOKENS = 8 / K::PER;  // tokens of a set
template <class K> constexpr int QKV = (HEADS + 2 * K::KV) * K::D;
template <class K, int KV> constexpr u32 EACH_K = K::KV * (KV ? KQ_REC<K_BITS<KV>> : K::D * 2);   // bytes of a position's keys, and of its values
template <class K, int KV> constexpr u32 EACH_V = K::KV * (KV ? KQ_REC<V_BITS<KV>> : K::D * 2);

extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);

// Where the keys and the values of position p lie.
template <class K, int KV> DEV void place(const AttnArgs& a, int p, u8*& kb, u8*& vb) {
    const u32 s0 = (u32)p % (u32)a.ring, i = s0 % BLOCK_POS;   // `ring` is a multiple of 16: 16 positions never run over its end
    kb = (u8*)a.k + (i64)(s0 / BLOCK_POS) * a.kstep + i * EACH_K<K, KV>; vb = (u8*)a.v + (i64)(s0 / BLOCK_POS) * a.vstep + i * EACH_V<K, KV>;
    if (p < a.first) {
        u8* b = a.old + (i64)(p / BLOCK_POS) * a.step;
        kb = b + (p % BLOCK_POS) * EACH_K<K, KV>; vb = b + EACH_K<K, KV> * BLOCK_POS + (p % BLOCK_POS) * EACH_V<K, KV>;
    }
}
// x, one of 512 numbers, one per thread, times the Hadamard matrix; the caller divides.
DEV f32 turn512(f32 x, f32* lds) {
    const int l = tid(), n = l & 31, w = l >> 5;
    const auto step = [&](f32 other, int bit) { x = other + (n & bit ? -x : x); };
    step(as_f32(xmask<1>(as_u32(x))), 1); step(as_f32(xmask<2>(as_u32(x))), 2); step(as_f32(xmask<4>(as_u32(x))), 4);
    step(as_f32(xmask<8>(as_u32(x))), 8); step(as_f32(swap16(as_u32(x))), 16);
    barrier();
    lds[l] = x;
    barrier();
    f32 s = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) { const f32 v = lds[j * 32 + n]; s += __builtin_popcount(w & j) & 1 ? -v : v; }
    return s;
}

// Queries and keys are normed, weighed and turned, values only normed. One group per head and token.
// Which group of a launch this is; or of one span of it, see the end.
struct Here {
    __attribute__((device, always_inline)) u32 x() const { return gid(); }
    __attribute__((device, always_inline)) u32 y() const { return gidy(); }
};
struct There {
    u32 gx, gy;
    __attribute__((device, always_inline)) u32 x() const { return gx; }
    __attribute__((device, always_inline)) u32 y() const { return gy; }
};
template <class K, int KV = 0, class Where = Here> DEV void prepare(const AttnArgs& a, const Where where = {}) {
    constexpr int D = K::D;
    LDS f32 r[D / 32], v[D];
    const int g = where.x(), t = where.y(), d = tid(), key = g - HEADS, pos = a.pos + t;
    u8 *kb, *vb;
    place<K, KV>(a, pos & ~3, kb, vb);
    f32 x = a.y[(i64)t * QKV<K> + g * D + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    f32 all = 0;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) all += r[i];
    x *= rsqrt(all * (1.0f / D) + 1e-6f);
    if (key >= K::KV) {
        if constexpr (KV) { x = turn512(x, v); kq_put_value<V_BITS<KV>>(vb + (key - K::KV) * 4 * KQ_REC<V_BITS<KV>>, d, pos & 3, kq_code<V_BITS<KV>>(x)); }
        else ((f16*)vb)[((key - K::KV) * D + d) * 4 + (pos & 3)] = (f16)x;
        return;
    }
    x *= (key < 0 ? a.wq : a.wk)[d];
    v[d] = x;
    barrier();
    const int half = D / 2, i = d & (half - 1);            // turns the pairs (i, i + D / 2)
    const double turn = (double)pos * a.turns[i];
    const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f, sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
    x = d < half ? v[i] * cs - v[i + half] * sn : v[i] * sn + v[i + half] * cs;
    if constexpr (KV) {                                    // queries are turned like keys: divided by 512, that leaves their products as they are
        x = turn512(x, v);
        if (key < 0) a.y[(i64)t * QKV<K> + g * D + d] = x * (1.0f / 512.0f);
        else kq_put_key<K_BITS<KV>>(kb + (pos & 3) * EACH_K<K, KV> + key * KQ_REC<K_BITS<KV>>, d, kq_code<K_BITS<KV>>(x));
    } else {
        if (key < 0) a.y[(i64)t * QKV<K> + g * D + d] = x; else ((f16*)kb)[((pos & 3) * K::KV + key) * D + d] = (f16)x;
    }
}

// chance(x) = e^x for x <= 0: what it is off by, |x| e^x of a unit in the last place of 1, is less than the sum of all chances is rounded by.
DEV f32 chance(f32 x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }
DEV f32 whole_score(f32 parts, f32 down) {
#pragma clang fp contract(off)
    return parts * down;
}
// The numbers of a step as they lie in memory, and what they stand for: of a wave's 16 S numbers part s, of the values the positions of group g.
template <class K, int KV> struct Keys {
    static constexpr int S = K::D / K::WAVES / 16;
    Operand k[S]; f16x4 v[S][FA_OP / 4];
    __attribute__((device, always_inline)) Operand key(int s, int) const { return k[s]; }
    __attribute__((device, always_inline)) f16x4 value(int s, int g, int) const { return v[s][g]; }
};
template <class K, int KV> requires (KV != 0) struct Keys<K, KV> {
    static constexpr int S = K::D / K::WAVES / 16;
    static_assert(S <= 2);                                 // they share a scale
    u32 k[S][KQ_WORDS<K_BITS<KV>>], v[S][FA_OP / 4]; f16 ks; f16x4 vs[FA_OP / 4];
    __attribute__((device, always_inline)) Operand key(int s, int half) const { return kq_operand<K_BITS<KV>>(k[s], half, ks); }
    __attribute__((device, always_inline)) f16x4 value(int s, int g, int e) const { return kq_four<V_BITS<KV>>(v[s][g], e, vs[g]); }
};

// `WAVES` waves share the numbers of a head: 16 S of them each. The scores of set w, the sum of what the waves found, are turned into
// chances by wave w alone. What a set has seen so far is `acc`, relative to its best score m; `sum` is that of the chances.
// PROMPT: for the layers far, whose time grows with the chat. It needs so few registers that two groups fit on a unit and one works while the other waits,
// so it fetches a step's keys and values one after the other and not ahead. Its groups start in another order: all tokens go over the same part of the
// keys before the next part's turn comes, so that these come from the card's caches and not from memory again for every four tokens.
template <class K, int LESS = 0, bool PROMPT = false, class Where = Here> DEV void attend(const AttnArgs& a, const Where where = {}) {
    constexpr int D = K::D, KV = K::KV, PER = K::PER, W = K::WAVES, SETS = K::SETS, S = Keys<K, LESS>::S, TOKENS = SETS * SET_TOKENS<K>;
    static_assert(W >= SETS);
    LDS f32x8 ex[SETS][W][16];                             // [set][wave][query + 8 (half of the wave)]
    LDS Operand chances[SETS][FA_OP == 8 ? 32 : 16];
    alignas(16) LDS u32 fading[4];                         // is any of the set's fades not 1?
    alignas(16) LDS f32 fades[SETS][2][4];
    const int head = where.x() % KV, sp = PROMPT ? where.y() : where.x() / KV, t0 = (PROMPT ? where.x() / KV : where.y()) * TOKENS, l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4, e8 = r & 7;
    const int d0 = w * (D / W), more = e8 | half << 3;
    auto token_of = [&](int set) { return t0 + set * SET_TOKENS<K> + e8 / PER; };
    auto low = [&](int p) { return p + 1 > a.window ? p + 1 - a.window : 0; };
    auto top_of = [&](int t) { return a.tops ? a.tops[t] : a.pos + t; };
    const int seen = (a.T - t0 + SET_TOKENS<K> - 1) / SET_TOKENS<K> < SETS ? (a.T - t0 + SET_TOKENS<K> - 1) / SET_TOKENS<K> : SETS;   // sets there are
    const int last = t0 + TOKENS < a.T ? t0 + TOKENS - 1 : a.T - 1, end = top_of(last) + 1;
    int k0, nk;
    if (a.unit) { k0 = (a.u0 + sp) * a.unit; nk = k0 + a.unit; }
    else { const int base = low(a.pos + t0) & ~15, span = ((end - base + a.parts - 1) / a.parts + 15) & ~15; k0 = base + sp * span; nk = k0 + span; }
    if (nk > end) nk = end;
    const int mine = token_of(w), there = w < SETS && mine < a.T, lo = there ? low(a.pos + mine) : 0, top = there ? top_of(mine) : -1;  // the keys this lane's query may see

    // queries: one exponent for a whole head, so that its waves' sums can be added as they are
    f32 big[SETS], down[SETS];
    Operand qo[SETS][S];
    auto query = [&](int set) { const int t = token_of(set); return a.y + (i64)(t < a.T ? t : t0) * QKV<K> + (head * PER + e8 % PER) * D + d0; };
    f32* pool = (f32*)ex;
#pragma unroll
    for (int m = 0; m < SETS; ++m) {
        const f32* q = query(m);
        big[m] = 0;
#pragma unroll
        for (int i = 0; i < 16 * S; ++i) big[m] = __builtin_fmaxf(big[m], __builtin_fabsf(q[i]));
        if (n < 8) pool[(m * W + w) * 8 + n] = big[m];
        if constexpr (PROMPT) __atomic_signal_fence(__ATOMIC_ACQ_REL);   // one set after the other
    }
    barrier();
#pragma unroll
    for (int m = 0; m < SETS; ++m)
#pragma unroll
        for (int v = 0; v < W; ++v) big[m] = __builtin_fmaxf(big[m], pool[(m * W + v) * 8 + e8]);
    barrier();
#pragma unroll
    for (int m = 0; m < SETS; ++m) {
        const f32* q = query(m);
        if constexpr (PROMPT) __asm__ volatile("" : "+v"(q));  // read again: to keep all of them from above would take the most registers of all
        int e = big[m] > 0 ? 15 - ((int)((as_u32(big[m]) >> 23) & 255) - 126) : 0;
        e = e < -100 ? -100 : e > 100 ? 100 : e;
        const f32 up = two_pow(e);
        down[m] = two_pow(-e);
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < FA_OP; ++j) {
                const f32 v = q[s * 16 + fa_col(n, j)] * up;
                const f16 hi = (f16)v;
                qo[m][s][j] = r < 8 ? hi : (f16)(v - (f32)hi);
            }
        if constexpr (PROMPT) __atomic_signal_fence(__ATOMIC_ACQ_REL);
    }
    f32x8 acc[SETS][S];
#pragma unroll
    for (int m = 0; m < SETS; ++m)
#pragma unroll
        for (int s = 0; s < S; ++s) acc[m][s] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f32 m = -3.4e38f, sum = 0;

    // Two steps' keys and values: one is worked on, the other on its way. Key row r of a step is its position r, value group g its positions
    // fa_col(n, 4 g) and the 3 after. Slots nobody has written yet are not read.
    Keys<K, LESS> line[2];
    constexpr u32 EACH = KV * D * 2;
    const int upper = fa_col(n, 0) >> 3;                    // which half of an operand is this lane's, where it holds only one
    const u32 mine_k = (head * D + d0 + fa_col(n, 0)) * 2, mine_v = (head * D + d0 + r) * 8;
    auto fetch = [&](int i0, Keys<K, LESS>& o, const bool keys, const bool values) __attribute__((always_inline)) {
        u8 *kb, *vb;
        place<K, LESS>(a, i0, kb, vb);
        const bool whole = i0 + 16 <= nk;
        if constexpr (LESS) {
            constexpr int KB = K_BITS<LESS>, VB = V_BITS<LESS>;
            const u8* rec = kb + (whole || i0 + r < nk ? r : 0) * EACH_K<K, LESS> + head * KQ_REC<KB>;
            const int seg = d0 >> 4;
            if (keys) {
#pragma unroll
                for (int s = 0; s < S; ++s) kq_fetch<KB>(rec, seg + s, upper, o.k[s]);
                o.ks = kq_scale<KB>(rec, seg);
            }
            if (values)
#pragma unroll
            for (int g = 0; g < FA_OP / 4; ++g) {
                const int first = fa_col(n, g * 4);
                const u8* four = vb + (whole || i0 + first < nk ? first : 0) * EACH_V<K, LESS> + head * (4 * KQ_REC<VB>);
#pragma unroll
                for (int s = 0; s < S; ++s) o.v[s][g] = kq_vword<VB>(four, d0 + s * 16 + r);
                o.vs[g] = kq_vscales<VB>(four, d0 + r);
            }
            __atomic_signal_fence(__ATOMIC_ACQ_REL);
            return;
        } else {
        const u32 kp = (whole || i0 + r < nk ? r : 0) * EACH + mine_k;
        if (keys)
#pragma unroll
        for (int s = 0; s < S; ++s) o.k[s] = *(const Operand*)(kb + kp + s * 32);
        if (values)
#pragma unroll
        for (int g = 0; g < FA_OP / 4; ++g) {
            const int first = fa_col(n, g * 4);
            const u32 vp = (whole || i0 + first < nk ? first : 0) * EACH + mine_v;
#pragma unroll
            for (int s = 0; s < S; ++s) o.v[s][g] = *(const f16x4*)(vb + vp + s * 128);
        }
        __atomic_signal_fence(__ATOMIC_ACQ_REL);           // else the compiler moves the loads to where they are used
        }
    };
    auto ahead = [&](int i0, Keys<K, LESS>& o) __attribute__((always_inline)) { fetch(i0, o, true, true); };
    auto work = [&](int i0, Keys<K, LESS>& o) __attribute__((always_inline)) {
        if constexpr (PROMPT) fetch(i0, o, true, false);
#pragma unroll
        for (int t = 0; t < SETS; ++t) if (t < seen) {
            f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int s = 0; s < S; ++s) sc = mmul(o.key(s, upper), qo[t][s], sc);
#pragma unroll
            for (int i = 0; i < 8; ++i) sc[i] += as_f32(xmask<8>(as_u32(sc[i])));   // the two parts of the query
            if (r < 8) ex[t][w][more] = sc;
        }
        barrier();
        if (w < seen) {
            f32x8 s = ex[w][0][more];
#pragma unroll
            for (int v = 1; v < W; ++v) s += ex[w][v][more];
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = whole_score(s[i], down[w]);
            if (i0 < lo || i0 + 15 > top)
#pragma unroll
                for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) < lo || i0 + fa_row(n, i) > top) s[i] = -__builtin_inff();  // no chance, even if there is no other
            f32 mx = -3.4e38f;
#pragma unroll
            for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
            mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
            const f32 mn = __builtin_fmaxf(m, mx), alpha = chance(m - mn);
            f32 ps = 0;
            f16 pv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32 p = chance(s[i] - mn);
                ps += p;
                const f32 v = p * 16384.0f;
                const f16 hi = (f16)v;
                pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
            }
            ps = ps + as_f32(swap16(as_u32(ps)));
            sum = __builtin_fmaf(sum, alpha, ps);
            m = mn;
            if (n < 8) fades[w][n & 1][n >> 1] = alpha;
            const u32 fade = __builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0;
            if (n == 0) fading[w] = fade;
            Operand to;
#if RDNA4
#pragma unroll
            for (int j = 0; j < 8; ++j) to[j] = pv[j];
            chances[w][n] = to;
#else
#pragma unroll
            for (int i = 0; i < 8; i += 2) {               // lanes 0 .. 15 write; the columns of the others lie between theirs
                const u32 own = __builtin_bit_cast(u32, (f16x2){pv[i], pv[i + 1]}), its = swap16(own);
                const f16x2 x = __builtin_bit_cast(f16x2, own), y = __builtin_bit_cast(f16x2, its);
                to[2 * i] = x.x; to[2 * i + 1] = y.x; to[2 * i + 2] = x.y; to[2 * i + 3] = y.y;
            }
            if (!half) chances[w][r] = to;
#endif
        }
        if constexpr (PROMPT) fetch(i0, o, false, true);
        barrier();
        const u32x4 f4 = *(const u32x4*)fading;
        const bool fade = __builtin_amdgcn_ballot_w32((f4.x | f4.y | f4.z | f4.w) != 0) != 0;
#pragma unroll
        for (int t = 0; t < SETS; ++t) if (t < seen) {
#if RDNA4
            if (fade) {
                const f32x4 e = *(const f32x4*)fades[t][0], o = *(const f32x4*)fades[t][1];
#pragma unroll
                for (int s = 0; s < S; ++s) acc[t][s] *= (f32x8){e.x, o.x, e.y, o.y, e.z, o.z, e.w, o.w};
            }
            const Operand po = chances[t][n];
#else
            if (fade) {
                const f32x4 f = *(const f32x4*)fades[t][half];            // component i of a result is query (2 i + half) % 8
#pragma unroll
                for (int s = 0; s < S; ++s) acc[t][s] *= (f32x8){f.x, f.y, f.z, f.w, f.x, f.y, f.z, f.w};
            }
            const Operand po = chances[t][r];
#endif
            const int t1 = t0 + t * SET_TOKENS<K>;
            if (i0 + 15 <= top_of(t1))
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    f16x4 v[FA_OP / 4];
#pragma unroll
                    for (int g = 0; g < FA_OP / 4; ++g) v[g] = o.value(s, g, r);
                    acc[t][s] = mmul(po, __builtin_bit_cast(Operand, v), acc[t][s]);
                }
            else
#pragma unroll 1
                for (int u = 0; u < SET_TOKENS<K> && t1 + u < a.T; ++u) {
                    const int most = top_of(t1 + u);
                    Operand own = po;
#pragma unroll
                    for (int j = 0; j < FA_OP; ++j) own[j] = e8 / PER == u ? own[j] : (f16)0;
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        f16x4 v[FA_OP / 4];
#pragma unroll
                        for (int g = 0; g < FA_OP / 4; ++g) {
                            const f16x4 all = o.value(s, g, r);
#pragma unroll
                            for (int k = 0; k < 4; ++k) v[g][k] = i0 + fa_col(n, g * 4) + k <= most ? all[k] : (f16)0;
                        }
                        acc[t][s] = mmul(own, __builtin_bit_cast(Operand, v), acc[t][s]);
                    }
                }
        }
    };
    if (l < 4) fading[l] = 0;
    if constexpr (PROMPT) {
#pragma unroll 1
        for (int i0 = k0; i0 < nk; i0 += 16) work(i0, line[0]);
    } else {
    if (k0 < nk) ahead(k0, line[0]);
#pragma unroll 1
    for (int i0 = k0; i0 < nk; i0 += 32) {
        if (i0 + 16 < nk) ahead(i0 + 16, line[1]);
        work(i0, line[0]);
        if (i0 + 16 >= nk) break;
        if (i0 + 32 < nk) ahead(i0 + 32, line[0]);
        work(i0 + 16, line[1]);
    }
    }
    // where the result of a set's query goes
    auto at = [&](int set, int e) { const int t = t0 + set * SET_TOKENS<K> + e / PER; return t < a.T ? ((i64)t * a.parts + sp) * HEADS + head * PER + e % PER : (i64)-1; };
    if (n < 8 && there) { const i64 p = at(w, n); a.dots[p * 2] = m; a.dots[p * 2 + 1] = sum; }
#pragma unroll
    for (int t = 0; t < SETS; ++t) if (t < seen)
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const int d = d0 + s * 16 + r;
#pragma unroll
            for (int i = 0; i < (RDNA4 ? 8 : 4); ++i) {
#if RDNA4
                const f32 o = acc[t][s][i] + as_f32(swap16(as_u32(acc[t][s][i])));
                const i64 p = half ? (i64)-1 : at(t, i);
#else
                const f32 o = acc[t][s][i] + acc[t][s][i + 4];
                const i64 p = at(t, 2 * i + half);
#endif
                if (p >= 0) a.part[p * D + d] = o;
            }
        }
}
// The parts weighed by their maxima, divided by the sum: the input of the output matrix. One group per head and token.
#ifdef MIX_SUMS                                            // `sums`: where those of the result go, of 32 numbers each (mix.h), or 0
#define AND_SUMS , f32* sums = nullptr
#else
#define AND_SUMS
#endif
template <class K, class Out = f16, int KV = 0, class Where = Here> DEV void join(const AttnArgs& a, const Where where = {} AND_SUMS) {
    const int h = where.x(), t = where.y(), d = tid();
    const i64 at = (i64)t * a.parts * HEADS + h;
    f32 mx = -3.4e38f, sum = 0, o = 0;
#pragma unroll 1
    for (int s = 0; s < a.parts; ++s) mx = __builtin_fmaxf(mx, a.dots[(at + s * HEADS) * 2]);
#pragma unroll 1
    for (int s = 0; s < a.parts; ++s) {
        const f32 w = __ocml_exp_f32(a.dots[(at + s * HEADS) * 2] - mx);
        sum += w * a.dots[(at + s * HEADS) * 2 + 1];
        o += w * a.part[(at + s * HEADS) * K::D + d];
    }
    o = o * (1.0f / 16384.0f) / sum;
    if constexpr (KV) { LDS f32 lds[512]; o = turn512(o, lds) * (1.0f / 512.0f); }
    ((Out*)a.x)[((i64)t * HEADS + h) * K::D + d] = (Out)o;
#ifdef MIX_SUMS
    if (sums) {
        const f32 s = lane_sum<32>((f32)(Out)o);
        if ((d & 31) == 0) sums[(h * K::D + d) / 32 * 16 + t] = s;
    }
#endif
}
// 192: the most registers with which 8 waves fit on a SIMD unit of RDNA 3, two groups on a pair of units with 4.
#ifndef FAR_REGS
#define FAR_REGS 192
#endif
#if RDNA2                                                  // it has fewer: two groups never fit there
#define FEW_REGS
#else
#define FEW_REGS __attribute__((amdgpu_num_vgpr(FAR_REGS)))
#endif
#ifndef NO_KERNELS                                         // whoever wants only the functions above
KERNEL WG(256) void a_prep_near(AttnArgs a) { prepare<Kind<false>>(a); }
KERNEL WG(512) void a_prep_far(AttnArgs a) { prepare<Kind<true>>(a); }
KERNEL WG(NEAR_WAVES * 32) void a_near(AttnArgs a) { attend<Kind<false>>(a); }
KERNEL WG(FAR_WAVES * 32) void a_far(AttnArgs a) { attend<Kind<true>>(a); }
FEW_REGS KERNEL WG(FAR_WAVES * 32) void p_far(AttnArgs a) { attend<FarPrompt, 0, true>(a); }
KERNEL WG(256) void a_join_near(AttnArgs a) { join<Kind<false>>(a); }
KERNEL WG(512) void a_join_far(AttnArgs a) { join<Kind<true>>(a); }
#ifdef MOE                                                 // whose passes want FP32
KERNEL WG(256) void a_join_near_f(AttnArgs a) { join<Kind<false>, f32>(a); }
KERNEL WG(512) void a_join_far_f(AttnArgs a) { join<Kind<true>, f32>(a); }
#endif
#define LESS_KERNELS(NAME, KV)                                                                   \
    KERNEL WG(512) void a_prep_far_##NAME(AttnArgs a) { prepare<Kind<true>, KV>(a); }            \
    KERNEL WG(FAR_WAVES * 32) void a_far_##NAME(AttnArgs a) { attend<Kind<true>, KV>(a); }              \
    FEW_REGS KERNEL WG(FAR_WAVES * 32) void p_far_##NAME(AttnArgs a) { attend<FarPrompt, KV, true>(a); }
LESS_KERNELS(i8, KV_I8)
LESS_KERNELS(k6, KV_K6V4)
LESS_KERNELS(q4, KV_Q4)
#ifdef MIX_SUMS
struct JoinArgs { AttnArgs a; f32* sums; };
KERNEL WG(256) void a_join_near_s(JoinArgs a) { join<Kind<false>>(a.a, Here{}, a.sums); }
KERNEL WG(512) void a_join_far_s(JoinArgs a) { join<Kind<true>>(a.a, Here{}, a.sums); }
KERNEL WG(512) void a_join_far_back_s(JoinArgs a) { join<Kind<true>, f16, 1>(a.a, Here{}, a.sums); }
#endif
KERNEL WG(512) void a_join_far_back(AttnArgs a) { join<Kind<true>, f16, 1>(a); }                // turns the result back
#ifdef MOE
KERNEL WG(512) void a_join_far_back_f(AttnArgs a) { join<Kind<true>, f32, 1>(a); }
#endif

#ifdef SPANS
// A pass for several chats, or one that goes past a length where `unit` changes: its rows are cut into spans, each with a chat's keys, a position and units of
// its own. The groups of all spans are one launch; each does exactly what it would do in a pass of its span alone.
struct Span { f16* k; f16* v; u8* old; i32 pos, row, T, u0, unit, parts, part, group; };  // `row`, `part`, `group`: how many are before it
struct SpansArgs { AttnArgs a; Span s[SPANS]; };                                          // behind the last one `row` and `group` are out of reach
template <class K, class Out = f16> DEV AttnArgs of_span(const SpansArgs& c, int i) {
    const Span& s = c.s[i];
    AttnArgs a = c.a;
    a.k = s.k; a.v = s.v; a.old = s.old; a.pos = s.pos; a.T = s.T; a.u0 = s.u0; a.unit = s.unit; a.parts = s.parts;
    a.y += (i64)s.row * QKV<K>; a.part += (i64)s.part * HEADS * K::D; a.dots += (i64)s.part * HEADS * 2;
    a.x = (f16*)((Out*)a.x + (i64)s.row * HEADS * K::D);
    return a;
}
DEV int span_of_row(const SpansArgs& c, int t) { int i = 0; while (i + 1 < SPANS && c.s[i + 1].row <= t) ++i; return i; }
template <class K, int KV = 0> DEV void prepare_spans(const SpansArgs& c) { const int i = span_of_row(c, gidy()); prepare<K, KV>(of_span<K>(c, i), There{gid(), gidy() - (u32)c.s[i].row}); }
template <class K, class Out, int KV = 0> DEV void join_spans(const SpansArgs& c) { const int i = span_of_row(c, gidy()); join<K, Out, KV>(of_span<K, Out>(c, i), There{gid(), gidy() - (u32)c.s[i].row}); }
template <class K, int KV = 0> DEV void attend_spans(const SpansArgs& c) {
    const int g = gid();
    int i = 0;
    while (i + 1 < SPANS && c.s[i + 1].group <= g) ++i;
    const u32 wide = K::KV * c.s[i].parts, in = g - c.s[i].group;
    attend<K, KV>(of_span<K>(c, i), There{in % wide, in / wide});
}
#ifdef MOE
typedef f32 Joined;
#else
typedef f16 Joined;
#endif
KERNEL WG(256) void c_prep_near(SpansArgs a) { prepare_spans<Kind<false>>(a); }
KERNEL WG(NEAR_WAVES * 32) void c_near(SpansArgs a) { attend_spans<Kind<false>>(a); }
KERNEL WG(256) void c_join_near(SpansArgs a) { join_spans<Kind<false>, Joined>(a); }
KERNEL WG(512) void c_join_far(SpansArgs a) { join_spans<Kind<true>, Joined>(a); }
KERNEL WG(512) void c_join_far_back(SpansArgs a) { join_spans<Kind<true>, Joined, 1>(a); }
#ifdef MIX_SUMS
struct JoinSpansArgs { SpansArgs a; f32* sums; };
template <class K, class Out, int KV = 0> DEV void join_spans(const SpansArgs& c, f32* sums) { const int i = span_of_row(c, gidy()); join<K, Out, KV>(of_span<K, Out>(c, i), There{gid(), gidy() - (u32)c.s[i].row}, sums + c.s[i].row); }
KERNEL WG(256) void c_join_near_s(JoinSpansArgs a) { join_spans<Kind<false>, Joined>(a.a, a.sums); }
KERNEL WG(512) void c_join_far_s(JoinSpansArgs a) { join_spans<Kind<true>, Joined>(a.a, a.sums); }
KERNEL WG(512) void c_join_far_back_s(JoinSpansArgs a) { join_spans<Kind<true>, Joined, 1>(a.a, a.sums); }
#endif
#define SPANS_FAR(NAME, KV)                                                                      \
    KERNEL WG(512) void c_prep_far##NAME(SpansArgs a) { prepare_spans<Kind<true>, KV>(a); }      \
    KERNEL WG(FAR_WAVES * 32) void c_far##NAME(SpansArgs a) { attend_spans<Kind<true>, KV>(a); }
SPANS_FAR(, 0)
SPANS_FAR(_i8, KV_I8)
SPANS_FAR(_k6, KV_K6V4)
SPANS_FAR(_q4, KV_Q4)
#endif
#endif
