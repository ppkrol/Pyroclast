// Pyroclast GPU kernels for the voice of MiniCPM-o 5.5 on RDNA 2, 3 and 4 (wave32), a module of their own: a small Llama that turns words into 25 sound
// tokens a second, a conformer and a diffusion transformer that turn those into a mel spectrogram, and a vocoder that turns that into sound.
// Everything is FP32 (the pitch and the phase of the voice FP64, as the authors have them) and there is no matrix unit in it: the networks are small, and
// their weights fit into neither f16 nor bf16 without a loss.
//
// What all threads of a wave read alike (inputs, queries) is read by the scalar unit, so rows of inputs are addressed with uniform indices only.
#include "prelude.h"
typedef f32 f32x16 __attribute__((ext_vector_type(16)));
typedef double f64;
typedef f64 f64x4 __attribute__((ext_vector_type(4)));
#define MAXI(a, b) ((a) > (b) ? (a) : (b))
#define MINI(a, b) ((a) < (b) ? (a) : (b))

DEV f32 sinf_(f32 x) {                                     // quarter turns taken off in three steps, then a polynomial
    const f32 n = __builtin_rintf(x * 0.636619772f);
    f32 r = __builtin_fmaf(n, -1.5707962513f, x); r = __builtin_fmaf(n, -7.5497894159e-8f, r); r = __builtin_fmaf(n, -5.3903029534e-15f, r);
    const f32 r2 = r * r;
    const f32 s = r + r * r2 * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * -1.9515295891e-4f));
    const f32 c = 1.0f + r2 * (-0.5f + r2 * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f)));
    const int q = (int)n;
    const f32 v = (q & 1) ? c : s;
    return (q & 2) ? -v : v;
}
DEV f32 cosf_(f32 x) {
    const f32 n = __builtin_rintf(x * 0.636619772f);
    f32 r = __builtin_fmaf(n, -1.5707962513f, x); r = __builtin_fmaf(n, -7.5497894159e-8f, r); r = __builtin_fmaf(n, -5.3903029534e-15f, r);
    const f32 r2 = r * r;
    const f32 s = r + r * r2 * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * -1.9515295891e-4f));
    const f32 c = 1.0f + r2 * (-0.5f + r2 * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f)));
    const int q = (int)n + 1;
    const f32 v = (q & 1) ? c : s;
    return (q & 2) ? -v : v;
}
DEV f32 snake(f32 x, f32 a) { const f32 s = sinf_(x * a); return x + s * s / (a + 1e-9f); }

enum { PLAIN, GELU, SILU, RELU, LEAKY };                   // the numbers in src/minicpm/voice/mod.rs
DEV f32 act(f32 v, int kind) {
    if (kind == GELU) return 0.5f * v * (1.0f + __ocml_tanh_f32(0.79788456080286535f * v * (1.0f + 0.044715f * v * v)));
    if (kind == SILU) return v / (1.0f + __ocml_exp_f32(-v));
    if (kind == RELU) return v > 0 ? v : 0.0f;
    if (kind == LEAKY) return v > 0 ? v : 0.01f * v;
    return v;
}

// ================================================================ matrices
// y[t] = act(W x[t] + b), or y[t] += gate * that. A thread has a row of the matrix, a group 256 rows for T tokens. The inputs may come in stretches of
// `seg` rows with `gap` rows between them (what a convolution needs from before each stretch), and may overlap: a row of `K` numbers begins every `xs`.
struct MulArgs { const void* w; const f32* b; const f32* x; f32* y; const f32* gate; i32 n, K, N, xs, seg, gap, act, glu; };
template <class W, int T> DEV void mul(const MulArgs& a) {
    typedef W W8_ __attribute__((ext_vector_type(8)));
    const int t0 = gid() * T, r = gidy() * 256 + tid();
    if (r >= a.N) return;
    const W* w = (const W*)a.w + (i64)r * a.K;
    const W* up = w + (i64)a.N * a.K;                      // a second matrix, whose results are the first one's gates
    const f32* x[T];
#pragma unroll
    for (int i = 0; i < T; ++i) { const int t = MINI(t0 + i, a.n - 1); x[i] = a.x + (i64)(t + t / a.seg * a.gap) * a.xs; }
    f32 c[T], u[T];
#pragma unroll
    for (int i = 0; i < T; ++i) c[i] = u[i] = 0;
    if (a.glu) {
        for (int k = 0; k < a.K; k += 8) {
            const W8_ v = *(const W8_*)(w + k), z = *(const W8_*)(up + k);
#pragma unroll
            for (int i = 0; i < T; ++i) {
                const f32x8 o = *(const f32x8*)(x[i] + k);
#pragma unroll
                for (int j = 0; j < 8; ++j) { c[i] += (f32)v[j] * o[j]; u[i] += (f32)z[j] * o[j]; }
            }
        }
    } else {
        for (int k = 0; k < a.K; k += 8) {
            const W8_ v = *(const W8_*)(w + k);
#pragma unroll
            for (int i = 0; i < T; ++i) {
                const f32x8 o = *(const f32x8*)(x[i] + k);
#pragma unroll
                for (int j = 0; j < 8; ++j) c[i] += (f32)v[j] * o[j];
            }
        }
    }
    const f32 b = a.b ? a.b[r] : 0.0f, g = a.gate ? a.gate[r] : 1.0f;
#pragma unroll
    for (int i = 0; i < T; ++i) {
        if (t0 + i >= a.n) break;
        f32 v = act(c[i] + b, a.act);
        if (a.glu) v *= u[i];
        f32* y = a.y + (i64)(t0 + i) * a.N + r;
        *y = a.gate ? *y + g * v : v;
    }
}
KERNEL WG(256) void o_mul(MulArgs a) { mul<f32, 8>(a); }
KERNEL WG(256) void o_mul_half(MulArgs a) { mul<f16, 8>(a); }        // weights in f16, as the file of the small Llama has them
KERNEL WG(256) void o_mul_half1(MulArgs a) { mul<f16, 1>(a); }       // for a single token
// y += v, for the residuals without a gate: with `gate` pointing at ones that would take a buffer of ones.
struct AddArgs { f32* y; const f32* v; i32 n; };
KERNEL WG(256) void o_add(AddArgs a) { for (int i = gid() * 4096 + tid(), e = MINI(a.n, (int)(gid() + 1) * 4096); i < e; i += 256) a.y[i] += a.v[i]; }

// ================================================================ norms, a group per token
struct NormArgs { const f32* x; f32* y; const f32* w; const f32* b; const f32* shift; const f32* scale; i32 N, seg, gap, how; f32 eps, times; const f32* had; f32* keep; };
enum { LAYER, RMS, MISH };
// y[t] = norm(x[t]) * w + b, then either (1 + scale) * that + shift, or mish of that, or `times` that. The outputs may have gaps before stretches: with
// `had` they are filled with what a stretch's last `gap` rows were last time, and `keep` gets those of now. A stretch must have as many rows.
KERNEL WG(256) void o_norm(NormArgs a) {
    LDS f32 part[8][2];
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * a.N;
    f32* y = a.y + (i64)(t + t / a.seg * a.gap) * a.N;
    auto total = [&](f32 v, int j) {
        v = lane_sum<32>(v);
        if ((l & 31) == 0) part[l >> 5][j] = v;
        barrier();
        f32 s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += part[i][j];
        barrier();
        return s;
    };
    f32 mean = 0, s = 0;
    if (a.how != RMS) { for (int i = l; i < a.N; i += 256) s += x[i]; mean = total(s, 0) / a.N; s = 0; }
    for (int i = l; i < a.N; i += 256) { const f32 d = x[i] - mean; s += d * d; }
    const f32 f = 1.0f / __builtin_sqrtf(total(s, 1) / a.N + a.eps);
    for (int i = l; i < a.N; i += 256) {
        f32 v = (x[i] - mean) * f;
        if (a.w) v = v * a.w[i] + (a.b ? a.b[i] : 0.0f);
        if (a.shift) v = v + v * a.scale[i] + a.shift[i];
        if (a.how == MISH) v *= __ocml_tanh_f32(v > 20.0f ? v : __ocml_log1p_f32(__ocml_exp_f32(v)));
        y[i] = v * a.times;
        const int in = t % a.seg, b = t / a.seg;
        if (a.had && in < a.gap) y[i - (i64)a.gap * a.N] = a.had[(i64)(b * a.gap + in) * a.N + i];
        if (a.had && in >= a.seg - a.gap) a.keep[(i64)(b * a.gap + in - (a.seg - a.gap)) * a.N + i] = y[i];
    }
}

// ================================================================ attention
#define D 64                                               // numbers per head
// Keys and values lie in slots, head by head: slot x (key 64 | value 64). Which slots a query looks at, `place` says, and their order is the order
// in time. So nothing is ever moved: what is no longer needed gives its slots to the next tokens.
struct LookArgs {
    const f32* qkv; void* kv; const i32* place; f32* y;    // projections q | k | v; the slots; the result, ready for the next matrix
    const f32* nq; const f32* nk;                          // norms of queries and keys, weights then biases (0: none)
    const f32* u; const f32* p;                            // the conformer: what is added to queries, and what distances are worth: distance + `zero` x heads x 64
    i64 plane;                                             // floats from one stretch's slots to the next one's
    i32 n, seg, heads, slots, keys, zero, pos, pad;        // tokens, tokens per stretch, slots in all, keys to look at; the small Llama has no `place`: slot = position
};
template <class S> DEV void turn(S* v, int pos) {          // the small Llama's rotation of a query or key: pairs (2i, 2i + 1)
#pragma unroll
    for (int i = 0; i < D / 2; ++i) {
        const f32 w = (f32)pos * __ocml_exp_f32(-9.210340371976184f * i / (D / 2)), c = cosf_(w), s = sinf_(w), a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}
// Files the tokens' keys and values away. `place[i]`, i < seg: the slot of token i of a stretch. A group per head and token.
template <class S, bool TURN> DEV void file_away(const LookArgs& a) {
    const int t = gid(), h = gidy(), l = tid(), W = a.heads * D;
    const f32* k = a.qkv + (i64)t * 3 * W + W + h * D;
    S* to = (S*)a.kv + (i64)(t / a.seg) * a.plane + ((i64)h * a.slots + (TURN ? a.pos + t : a.place[t % a.seg])) * 2 * D;
    f32 v = k[l];
    if (a.nk) {
        const f32 mean = lane_sum<32>(k[l & 31] + k[32 + (l & 31)]) / D, d0 = k[l & 31] - mean, d1 = k[32 + (l & 31)] - mean;
        v = (v - mean) / __builtin_sqrtf(lane_sum<32>(d0 * d0 + d1 * d1) / D + 1e-5f) * a.nk[l] + a.nk[D + l];
    }
    if (TURN) {
        const f32 w = (f32)(a.pos + t) * __ocml_exp_f32(-9.210340371976184f * (l >> 1) / (D / 2)), c = cosf_(w), s = sinf_(w);
        v = (l & 1) ? k[l - 1] * s + v * c : v * c - k[l + 1] * s;
    }
    to[l] = (S)v;
    to[D + l] = (S)k[W + l];
}
KERNEL WG(64) void o_keys(LookArgs a) { file_away<f32, false>(a); }
KERNEL WG(64) void o_keys_half(LookArgs a) { file_away<f16, true>(a); }
// A group per head and query.
template <class S, bool TURN, int MOST> DEV void look(const LookArgs& a, f32 (&s)[MOST], f32 (&part)[8][D + 1], f32 (&q)[2][D]) {
    typedef S S8 __attribute__((ext_vector_type(8)));
    const int t = gid(), h = gidy(), l = tid(), W = a.heads * D;
    const f32* from = a.qkv + (i64)t * 3 * W + h * D;
    const S* kv = (const S*)a.kv + (i64)(t / a.seg) * a.plane + (i64)h * a.slots * 2 * D;
    if (l < D) {
        f32 v = from[l];
        if (a.nq) {
            const f32 mean = lane_sum<32>(from[l & 31] + from[32 + (l & 31)]) / D, d0 = from[l & 31] - mean, d1 = from[32 + (l & 31)] - mean;
            v = (v - mean) / __builtin_sqrtf(lane_sum<32>(d0 * d0 + d1 * d1) / D + 1e-5f) * a.nq[l] + a.nq[D + l];
        }
        if (TURN) {
            const f32 w = (f32)(a.pos + t) * __ocml_exp_f32(-9.210340371976184f * (l >> 1) / (D / 2)), c = cosf_(w), z = sinf_(w);
            v = (l & 1) ? from[l - 1] * z + v * c : v * c - from[l + 1] * z;
        }
        q[0][l] = v + (a.u ? a.u[h * D + l] : 0.0f);
        q[1][l] = v + (a.u ? a.u[(a.heads + h) * D + l] : 0.0f);
    }
    barrier();
    const int keys = TURN ? a.pos + t + 1 : a.keys;        // the small Llama sees nothing that comes later
    const int self = keys - a.seg + t % a.seg;             // where the query itself stands among the keys (the conformer)
    f32 m = -3.4e38f;
    for (int j = l; j < keys; j += 256) {
        const S* k = kv + (i64)(TURN ? j : a.place[j]) * 2 * D;
        f32 v = 0;
        for (int d = 0; d < D; d += 8) {
            const S8 b = *(const S8*)(k + d);
#pragma unroll
            for (int i = 0; i < 8; ++i) v += q[0][d + i] * (f32)b[i];
        }
        if (a.p) {
            const f32* p = a.p + ((i64)(self - j + a.zero) * a.heads + h) * D;
            for (int d = 0; d < D; d += 8) {
                const f32x8 b = *(const f32x8*)(p + d);
#pragma unroll
                for (int i = 0; i < 8; ++i) v += q[1][d + i] * b[i];
            }
        }
        s[j] = v *= 0.125f;
        m = v > m ? v : m;
    }
    auto mg = [&](u32 o) { const f32 f = as_f32(o); m = f > m ? f : m; };
    mg(xmask<1>(as_u32(m))); mg(xmask<2>(as_u32(m))); mg(xmask<4>(as_u32(m))); mg(xmask<8>(as_u32(m))); mg(swap16(as_u32(m)));
    if ((l & 31) == 0) part[l >> 5][D] = m;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = part[i][D] > m ? part[i][D] : m;
    barrier();
    f32 z = 0; f32x8 o[D / 8];
#pragma unroll
    for (int i = 0; i < D / 8; ++i) o[i] = (f32x8)(0.0f);
    for (int j = l; j < keys; j += 256) {
        const S* v = kv + (i64)(TURN ? j : a.place[j]) * 2 * D + D;
        const f32 e = __ocml_exp_f32(s[j] - m);
        z += e;
#pragma unroll
        for (int d = 0; d < D / 8; ++d) o[d] += e * __builtin_convertvector(*(const S8*)(v + d * 8), f32x8);
    }
    z = lane_sum<32>(z);
    if ((l & 31) == 0) part[l >> 5][D] = z;
#pragma unroll
    for (int d = 0; d < D; ++d) { const f32 v = lane_sum<32>(o[d / 8][d % 8]); if ((l & 31) == 0) part[l >> 5][d] = v; }
    barrier();
    if (l >= D) return;
    f32 v = 0; z = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v += part[i][l]; z += part[i][D]; }
    a.y[(i64)t * W + h * D + l] = v / z;
}
KERNEL WG(256) void o_look(LookArgs a) { LDS f32 s[1024]; LDS f32 part[8][D + 1]; LDS f32 q[2][D]; look<f32, false>(a, s, part, q); }
KERNEL WG(256) void o_look_half(LookArgs a) { LDS f32 s[4096]; LDS f32 part[8][D + 1]; LDS f32 q[2][D]; look<f16, true>(a, s, part, q); }

// What the small Llama hears of a word: its embedding plus what the language model thought at it, projected and brought to length 1.
struct CondArgs { const f32* word; const f32* v; f32* y; i32 N; };
KERNEL WG(256) void o_cond(CondArgs a) {
    LDS f32 part[8];
    const int t = gid(), l = tid();
    const f32* v = a.v + (i64)t * a.N;
    f32 s = 0;
    for (int i = l; i < a.N; i += 256) s += v[i] * v[i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) part[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += part[i];
    const f32 f = 1.0f / MAXI(__builtin_sqrtf(s), 1e-12f);
    for (int i = l; i < a.N; i += 256) a.y[(i64)t * a.N + i] = a.word[(i64)t * a.N + i] + v[i] * f;
}

// ================================================================ the diffusion: what goes in, and a step with what comes out
// Row t of both stretches: x | mu | speaker | nothing, the second stretch with nothing but x.
struct StepArgs { f32* x; const f32* mu; const f32* spk; const f32* d; f32* in; i32 T; f32 dt; };
KERNEL WG(256) void o_begin(StepArgs a) {
    const int t = gid(), c = tid(), b = gidy();
    f32* in = a.in + (i64)(b * a.T + t) * 320 + c;
    if (c < 80) *in = a.x[t * 80 + c]; else if (c < 160) *in = b ? 0.0f : a.mu[t * 80 + c - 80]; else if (c < 240) *in = b ? 0.0f : a.spk[c - 160]; else *in = 0.0f;
    if (c < 64) in[256] = 0.0f;
}
KERNEL WG(80) void o_step(StepArgs a) { const int i = gid() * 80 + tid(); a.x[i] += (1.7f * a.d[i] - 0.7f * a.d[(i64)a.T * 80 + i]) * a.dt; }
struct MoveArgs { const f32* from; f32* to; i32 n; f32 slope; };                   // `slope` of what is below nothing
struct WideArgs { const f32* from; f64* to; i32 n, all; };                        // `all` numbers, those from `n` on are nothing
KERNEL WG(256) void o_wide(WideArgs a) { for (int i = gid() * 4096 + tid(), e = MINI(a.all, (int)(gid() + 1) * 4096); i < e; i += 256) a.to[i] = i < a.n ? (f64)a.from[i] : 0.0; }
KERNEL WG(256) void o_move(MoveArgs a) { for (int i = gid() * 4096 + tid(), e = MINI(a.n, (int)(gid() + 1) * 4096); i < e; i += 256) { const f32 v = a.from[i]; a.to[i] = v > 0 ? v : v * a.slope; } }

// ================================================================ convolutions in time
// y[t] = sum over j of W[j] x[(t * stride + j * dil - left) / up], rounded down; rows before the first and behind the last must be there and be nothing.
// Then, in this order: the bias, the snake with `alpha`, or `slope` of what is below nothing; `add` that row; the output, `scale` times.
struct ConvArgs { const void* w; const void* b; const void* x; void* y; const f32* alpha; const f32* add; i32 n, C, N, ks, stride, dil, left, up; f32 slope, scale; i32 more, elu; };
template <class F, class F4, int T> DEV void conv(const ConvArgs& a) {
    const int t0 = gid() * T, r = gidy() * 64 + tid();
    if (r >= a.N) return;
    const F* w = (const F*)a.w + (i64)r * a.ks * a.C;
    F c[T];
#pragma unroll
    for (int i = 0; i < T; ++i) c[i] = 0;
    for (int j = 0; j < a.ks; ++j) {
        const F* x[T];
#pragma unroll
        for (int i = 0; i < T; ++i) {
            const int t = MINI(t0 + i, a.n - 1), at = t * a.stride + j * a.dil - a.left;
            x[i] = (const F*)a.x + (i64)(at >= 0 ? at / a.up : -((a.up - 1 - at) / a.up)) * a.C;
        }
        const F* v = w + (i64)j * a.C;
        for (int k = 0; k < a.C; k += 4) {
            const F4 e = *(const F4*)(v + k);
#pragma unroll
            for (int i = 0; i < T; ++i) {
                const F4 o = *(const F4*)(x[i] + k);
#pragma unroll
                for (int q = 0; q < 4; ++q) c[i] += e[q] * o[q];
            }
        }
    }
    const F b = ((const F*)a.b)[r];
#pragma unroll
    for (int i = 0; i < T; ++i) {
        if (t0 + i >= a.n) break;
        F v = c[i] + b;
        if constexpr (sizeof(F) == 4) {
            if (a.alpha) v = snake(v, a.alpha[r]); else if (a.slope != 1.0f) v = v > 0 ? v : v * a.slope;
            if (a.add) v += a.add[(i64)(t0 + i) * a.N + r];
            f32* y = (f32*)a.y + (i64)(t0 + i) * a.N + r;
            *y = v * a.scale + (a.more ? *y : 0.0f);
        } else {
            if (a.elu) v = v > 0 ? v : __ocml_exp_f64(v) - 1.0;
            ((F*)a.y)[(i64)(t0 + i) * a.N + r] = v;
        }
    }
}
KERNEL WG(64) void o_conv(ConvArgs a) { conv<f32, f32x4, 8>(a); }
KERNEL WG(64) void o_conv_f64(ConvArgs a) { conv<f64, f64x4, 2>(a); }
struct SnakeArgs { const f32* x; f32* y; const f32* alpha; i32 n, N; };
KERNEL WG(256) void o_snake(SnakeArgs a) { for (int i = gid() * 4096 + tid(), e = MINI(a.n * a.N, (int)(gid() + 1) * 4096); i < e; i += 256) a.y[i] = snake(a.x[i], a.alpha[i % a.N]); }

// ================================================================ the source of the voice
#define HOP 480
struct PitchArgs { const f64* x; const f64* w; f64* phase; f64* cyc; f32* f0; i32 n; };
// The pitch of each frame, and with it how far each of nine harmonics has turned at its end. One group: a frame needs the one before it.
KERNEL WG(64) void o_pitch(PitchArgs a) {
    LDS f64 part[2];
    const int l = tid();
    for (int t = 0; t < a.n; ++t) {
        f64 s = 0;
        for (int i = l; i < 512; i += 64) s += a.x[(i64)t * 512 + i] * a.w[i];
        // the sum over the group, in FP64 through LDS
        LDS f64 all[64];
        all[l] = s;
        barrier();
        if (l == 0) { f64 v = a.w[512]; for (int i = 0; i < 64; ++i) v += all[i]; part[0] = v < 0 ? -v : v; }
        barrier();
        const f64 f = (f64)(f32)part[0];                   // the authors go on with the pitch in FP32, but add up in FP64
        if (l == 0) a.f0[t] = (f32)f;
        if (l < 9) {
            f64 inc = (f64)((f32)f) * (l + 1) / 24000.0;
            inc -= __builtin_floor(inc);
            f64 p = a.phase[l] + inc * HOP;
            p -= __builtin_floor(p);
            a.phase[l] = p;
            a.cyc[t * 9 + l] = p;
        }
        barrier();
    }
}
struct SourceArgs { const f64* cyc; const f32* f0; const f32* noise; const f32* w; f32* y; i32 n; };
// A group per frame. The pitch holds for all of its 480 samples, and so does, in this vocoder, the phase.
KERNEL WG(240) void o_source(SourceArgs a) {
    LDS f32 wave[9];
    const int t = gid(), l = tid();
    const bool voiced = a.f0[t] > 10.0f;
    if (l < 9) wave[l] = voiced ? 0.1f * sinf_((f32)(a.cyc[t * 9 + l] * 6.283185307179586)) : 0.0f;
    barrier();
    const f32 loud = voiced ? 0.003f : 0.1f / 3;
    for (int i = l; i < HOP; i += 240) {
        f32 s = a.w[9];
#pragma unroll
        for (int h = 0; h < 9; ++h) s += (wave[h] + loud * a.noise[((i64)t * HOP + i) * 9 + h]) * a.w[h];
        a.y[(i64)t * HOP + i] = __ocml_tanh_f32(s);
    }
}
// Windows of 16 samples, 4 apart, and back. A spectrum has 9 parts: real ones, then imaginary ones, in rows of `N` numbers.
struct WindowArgs { const f32* x; f32* y; i32 n, frames, N, out; };
DEV f32 turn16(int i, bool sine) { return sine ? sinf_(0.39269908169872414f * (i & 15)) : cosf_(0.39269908169872414f * (i & 15)); }
DEV f32 hann(int i) { return 0.5f - 0.5f * turn16(i, false); }
KERNEL WG(192) void o_windows(WindowArgs a) {
    const int m = gid() * 8 + tid() / a.N, c = tid() % a.N;
    if (m >= a.frames) return;
    f32 s = 0;
    if (c < 18) for (int i = 0; i < 16; ++i) {
        int at = m * 4 + i - 8;
        at = at < 0 ? -at : at >= a.n ? 2 * (a.n - 1) - at : at;
        s += hann(i) * a.x[at] * (c < 9 ? turn16(i * c, false) : -turn16(i * (c - 9), true));
    }
    a.y[(i64)m * a.N + c] = s;
}
KERNEL WG(256) void o_sound(WindowArgs a) {
    const int i = gid() * 256 + tid();
    if (i >= a.out) return;
    f32 s = 0, w = 0;
    const int at = i + 8;
    for (int m = MAXI(0, (at - 12) / 4); m <= at / 4 && m < a.frames; ++m) {
        const int n = at - m * 4;
        const f32* x = a.x + (i64)m * 18;
        f32 v = 0;
        for (int k = 0; k < 9; ++k) {
            const f32 e = __ocml_exp_f32(x[k]), size = e < 100.0f ? e : 100.0f, angle = sinf_(x[9 + k]);
            const f32 re = size * cosf_(angle), im = size * sinf_(angle), one = k == 0 || k == 8 ? re * turn16(n * k, false) : 2.0f * (re * turn16(n * k, false) - im * turn16(n * k, true));
            v += one;
        }
        const f32 h = hann(n);
        s += v / 16 * h;
        w += h * h;
    }
    s /= w > 1e-8f ? w : 1e-8f;
    a.y[i] = s > 0.99f ? 0.99f : s < -0.99f ? -0.99f : s;
}
