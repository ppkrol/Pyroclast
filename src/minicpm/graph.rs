// MiniCPM-o 5.5 on the GPU: what a pass and a prompt's chunk launch. Included by mod.rs after src/engine.rs.
// The linear attention's states are kept as Qwen4's are, one for every token of a pass; keys and values lie at the end of the arena, in
// blocks of 4096 positions growing downwards.
use super::canvas::Cursor;
use crate::gemma::{cut, unit, units, Attn as Whole, UNITS};

/// Numbers in an expert's input, and its result.
const XI: usize = H;
const XM: usize = 512;
const XO: usize = H;
const XG: (u32, u32) = ((2 * XM / 256) as u32, (XO / 256) as u32);
const XT: (usize, u32) = (128, 256); // tokens of one expert per GPU group, and its threads
const MAIL: usize = 16384; // bytes per mail
const IMG: u32 = crate::tok::qwen::IMG;
const LOGITS: usize = 262144; // floats per row of logits; those past the vocabulary are never drawn
const AHEAD_TOKENS: usize = 40;
const FORESEEN: usize = 0;
const WARM: usize = 0;
const WARMED: f32 = 1.0;
fn touch(_: &Model, _: usize, _: usize, _: usize) {}
const TURNS: bool = false;
const HINT: usize = 0;
const LONG_CHUNK: usize = 16384; // no larger ones for long prompts: nobody has tried them here
const SSD_CHUNK: usize = 8192;
const MAX_PARTS: usize = PARTS;
const ABATCH: usize = 128;
const SHARES: bool = true; // the GPU helps with experts that are not in VRAM
const DRAFT_WORTH: f32 = 0.5;
const DRAFT_LEAVES: bool = false;
const VT: usize = 6; // most tokens in one decode pass; the kernels of Qwen4 know this number too
const DRAFTS: usize = 5;
/// Milliseconds of a pass, by its tokens: a guess for the start.
const PACE: [(f32, f32); 2] = [(1.0, 7.0), (1.6, 9.0)];
const SLOW: f32 = 40.0;
const RING: usize = VT + 1; // recurrent states: one before and one after every token of a pass
const FEW_STATES: usize = 5; // on cards under ROOMY: four tokens per pass
const ROOMY: usize = 22 << 30;
const ONE_STATE: bool = false;
const SHOWN: usize = H * 4; // bytes per token of the final hidden states
const GDNS: usize = BLOCKS - ATTN;
const BLOCK: usize = (98304 + HV * 3200) * 2; // bytes per 16 tokens from p_gdn_blocks
const CONV: usize = GCONV * 3 * 4;
const SSM: usize = HV * 128 * 128 * 4;
const STATE: usize = GDNS * (CONV + SSM);

const GH: u32 = (H / 8) as u32; // threads of a group that goes over the whole width
const HG: u32 = 64; // that multiplies a matrix with H columns
const G_OUT: u32 = (AH * 8) as u32; // or one with a column for every output of an attention
const NA: u32 = AH as u32;
const NV: u32 = HV as u32;
const N_READY: u32 = NA + 2; // groups per token: queries, keys with values
const N_ONE: u32 = (EXPERTS / 4 + XM / 4) as u32; // router and shared expert's first half; two more per token
const N_X1: u32 = (KX * 2 * XM / 64) as u32; // per token: the experts' first halves
const N_S2: u32 = (H / 64) as u32; // the shared expert's second half
const N_X2: u32 = (KX * H / 64) as u32; // per token: the experts' second halves
const QKV: usize = (AH + 4) * 256; // from one token's queries to the next one's, see gattn.h
const OUTS: usize = AH * 256; // numbers of an attention's result
const PBATCH: usize = 512; // tokens of a prompt per launch of the attention itself
const PPARTS: usize = 4; // parts the keys are cut into for each group of them
const PTOKENS: usize = 3; // tokens a group of p_attend takes
/// The same for d_attend. RDNA 2 has fewer registers.
fn dtokens() -> usize { if hip::gpu().rdna2() { 3 } else { 4 } }

/// Bytes of the keys and the values of a layer in a block of 4096 positions, and of all layers.
fn kv_kv_layer(_: Kv) -> usize { KV_POS * 2 * 512 * 2 }
fn kv_kv_block(kv: Kv) -> usize { ATTN * kv_kv_layer(kv) }
fn kv_stage_layer(kv: Kv) -> usize { kv_kv_layer(kv) }
fn kv_block(kv: Kv) -> Result<usize, String> { if kv != Kv::F16 { return Err(format!("--kv {}: MiniCPM-o keeps its context in f16 only", kv.name())); } Ok(kv_kv_block(kv)) }
const KV_IDX_BLOCK: usize = 0;
struct SpillKernels;
impl SpillKernels { fn new(_: &Module) -> SpillKernels { SpillKernels } }

// ---------------------------------------------------------------- kernel arguments: of kernels/qwen4.cpp
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct MulK { w: Ptr, x: Ptr, y: Ptr, rows: i32, n: i32, fmt: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdnA { x: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, out: Ptr, st: [Ptr; RING], c: u64, s: u64, ring: i32, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGdn { x: Ptr, c: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, conv_in: Ptr, conv_out: Ptr, ssm_in: Ptr, ssm_out: Ptr, o: Ptr, prep: Ptr, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnAA { router: Ptr, sh: Ptr, gate: Ptr, x: Ptr, logits: Ptr, sy: Ptr, sg: Ptr, rscale: f32, sscale: f32, mail: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnA { arena: Ptr, route: Ptr, x: Ptr, ey: Ptr, sh: Ptr, sy: Ptr, sg: Ptr, us: Ptr, part: Ptr, scale: f32, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteShareA { r: RouteA, cpu: f32, gpu: f32, begin: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnBothA { f: FfnA, ram: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PMul { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, scale: f32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PMulK { w: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, fmt: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PFirst { w: Ptr, x: Ptr, y: Ptr, t: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRoute { logits: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertA { groups: Ptr, tasks: Ptr, lat: Ptr, inter: Ptr, part: Ptr, kind: i32 }
// ---------------------------------------------------------------- and of kernels/minicpm.cpp
#[repr(C)] #[derive(Clone, Copy)] struct WordA { table: Ptr, ids: Ptr, h: Ptr }
#[repr(C)] #[derive(Clone, Copy, Default)] struct NextA { h: Ptr, u: Ptr, w: Ptr, x: Ptr, route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, wts: Ptr, on: Ptr, input: Ptr, gate: Ptr, seq: u32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct MiniA { a: Whole, p: Ptr, rot: Ptr, place: Ptr, placed: i32, shift: i32, eps: f32, pad: i32 }

kernels! {
    d_table d_token d_copy d_flag d_stamp s_adjust s_max s_gum s_sum s_pick t_hist t_pick t_count t_emit m_sum m_pick
    p_conv p_gdn_blocks p_gdn_scan d_route d_route_share d_ffn1 d_ffn1_both p_mul p_mul_q8 p_mul_k p_router p_route p_shared1 p_expert1 p_expert2
}
batch_kernels! { d_mul_2048 d_mul_4096 d_head d_mulq_4096 d_mulk_2048 d_mulk_4096 d_ffn_a d_ffn2 d_ffn2_both }
#[derive(Clone, Copy)]
struct Mini { words: Kernel, d_gdn: Kernel, p_gdn_norm: Kernel, d_next: Kernel, p_next: Kernel, d_next_moe: Kernel, p_next_moe: Kernel, d_ready: Kernel, p_ready: Kernel, d_attend: Kernel, p_attend: Kernel, d_gated: Kernel, p_gated: Kernel }
/// The kernels of this model alone. Nothing here is read from a table on the drive.
struct Near { k: Mini, /// a live conversation (live.rs), and for its next pass: from which row on something else stands than a word, where it lies in RAM, and how many rows
    hearing: Option<Hearing>, instead: Vec<(usize, Ptr, usize)>, /// for its next prompt: words that stand for stand-ins, and where the first token stands in time
    marks: Vec<(usize, u32)>, from: Option<Cursor>, /// the last token was a picture's
    within: bool }
impl Near {
    fn new(_: &Model, _: usize) -> Near {
        let m = Module::load(hip::gpu().minicpm()).unwrap_or_else(|e| panic!("{e}"));
        let k = |n: &str| m.get(n);
        let k = Mini { words: k("m_words"), d_gdn: k("d_gdn"), p_gdn_norm: k("p_gdn_norm"), d_next: k("d_next"), p_next: k("p_next"), d_next_moe: k("d_next_moe"), p_next_moe: k("p_next_moe"), d_ready: k("d_ready"), p_ready: k("p_ready"), d_attend: k("d_attend"), p_attend: k("p_attend"), d_gated: k("d_gated"), p_gated: k("p_gated") };
        std::mem::forget(m);
        Near { k, hearing: None, instead: vec![], marks: vec![], from: None, within: false }
    }
}

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy, Default)]
struct Scratch {
    /// the stream; inputs of a layer's first half (and of the output matrix) and of its second; results of the first half and of the shared expert
    h: Ptr, xa: Ptr, lat: Ptr, um: Ptr, us: Ptr,
    /// a projection, its convolution, queries, the attention's parts and what they weigh, its result
    proj: Ptr, conv: Ptr, q: Ptr, apart: Ptr, dots: Ptr, o: Ptr,
    logits: Ptr, route: Ptr, sy: Ptr, ey: Ptr, sg: Ptr, part: Ptr, inter: Ptr, groups: Ptr, tasks: Ptr,
    place: Ptr, // positions of a chunk's tokens, with pictures
    list: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, red: Ptr, vocab: Ptr, token: Ptr, // drawing a token
}
#[derive(Default)]
struct Own;
impl Own { fn new(_: &mut Vram) -> Own { Own } }
impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram) -> Scratch {
        Scratch {
            route: v.get(2048), sy: v.get(VT * XM * 4), ey: v.get(VT * KX * XM * 4), sg: v.get(256), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024),
            red: v.get(VT * 2048), vocab: v.get(VT * LOGITS * 4), token: v.get(256), list: v.get(VT * 2048 * 4), place: v.get((1 << 15) * 8), ..Scratch::default()
        }
    }
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, _: usize) -> Scratch {
        let one = c <= VT; // decode: FP32 everywhere
        let (sub, f, looks) = (c.min(SUB), if one { 4 } else { 2 }, if one { c * UNITS } else { PBATCH * PPARTS });
        Scratch {
            h: get(c * H * 4), xa: get(c * H * 4), lat: get(c * H * f), um: get(sub * H * f), us: get(c * H * f), proj: get(sub * GDIM.max(PROJ) * f), conv: get(if one { 0 } else { sub * GCONV * 2 }),
            q: get(sub * QKV * 4), apart: get(looks * OUTS * 4), dots: get(looks * AH * 8), o: get(sub.next_multiple_of(16) * OUTS * f), logits: get(c * EXPERTS * 4), part: get(c * KX * H * 4),
            inter: get(if one { 0 } else { (TASKS.min(c * KX).max(c) * XM * 2).max(sub.div_ceil(16) * BLOCK) }), groups: get(if one { 4096 } else { 1 << 20 }), tasks: get(c * KX * 4 + 4096), ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}

impl Engine {
    fn swap_own(&mut self, _: &mut Own) {}
    fn past(&self, _: &Own) -> Ptr { 0 }
    fn share_test(&self) -> Result<String, String> { Err("share-test knows Qwen4's kernels, which this model shares: run it with a Qwen4 file".into()) }
    fn step_by_step(&self) -> bool { false }
    fn soon(&mut self, _: &[u32]) {}
    fn now(&mut self, _: &[u32]) {}
    fn now_too(&mut self, _: &[u32]) {}
    fn near_over(&mut self) {}
    fn near_next(&mut self, _: &[u32], _: Option<usize>) {}
    fn complete(&self) -> bool { true }
    fn inside(&self, _: usize) -> Option<(usize, Ptr)> { None }
    fn tokens_after(&self, t: usize) -> usize { t }
    fn for_draft(&self) -> Ptr { self.sc.xa }
    /// Several chats take turns: no pass serves more than one.
    fn shares(&self) -> bool { false }
    fn forget(&mut self) {}
    fn draft_catch_up(&mut self, _: u32) {}
    /// This model has no draft head: guesses only come from the chat itself.
    fn draft(&mut self, _: u32, _: usize, _: (&Sampling, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) { (0, vec![]) }
    fn uncut(&self, _: usize, t: usize) -> usize { t }
    fn prompt_pairs(&mut self, _: &[u32], _: usize, _: usize) {}
    fn restored(&self) {}
    /// Without a table: what all tokens behind the present ones are moved by.
    fn turned(&mut self) {
        let mut c = Cursor::default();
        for &t in &self.tokens { c.step(t); }
        self.placed = (0, 0, self.tokens.len() as i32 - c.next() as i32);
    }
    /// The positions of the chunk `ids`, if there are pictures in it.
    fn place_tokens(&mut self, ids: &[u32]) {
        if !ids.iter().any(|t| t >> 31 == 1) && self.tokens.last().is_none_or(|t| t >> 31 == 0) { return; } // `placed.2` holds from the last picture on
        let (pos, mut c) = (self.tokens.len(), self.near.from.unwrap_or_default());
        if self.near.from.is_none() { for &t in &self.tokens { c.step(t); } }
        let v: Vec<[u32; 2]> = ids.iter().map(|&t| c.step(t)).collect();
        self.main.copy_h2d(self.sc.place, v.as_ptr() as _, v.len() * 8);
        self.main.sync();
        let end = (pos + ids.len()) as i32;
        self.placed = (self.sc.place.wrapping_sub((pos * 8) as Ptr), end, end - c.next() as i32);
    }
    fn profile_decode(&mut self) { println!("no timings of single kernels for this model: PYROCLAST_STAMPS=1 with bench"); }
    pub fn profile_prefill(&mut self) {}
    pub fn verify_indexer(&self) -> Result<String, String> { Ok("none in this model".into()) }

    fn run_experts(&self, layer: usize, b: &Batch, (_, th, first, second): (usize, u32, Kernel, Kernel)) {
        let (sc, n) = (&self.sc, (b.g1 - b.g0) as u32);
        let x = ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part, kind: self.m.kinds[layer] as i32 };
        self.main.launch(first, (XG.0, n), th, &x);
        self.main.launch(second, (XG.1, n), th, &x);
    }
    fn expert_shape(&self, _: usize) -> (usize, u32, Kernel, Kernel) { (XT.0, XT.1, self.k.p_expert1, self.k.p_expert2) }
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) { self.gemv_to(m, x, y, t, if m.n == VOCAB { LOGITS } else { m.n }) }
    /// y = W x for the tokens of a pass, all FP32. Rows of the result lie `stride` values apart.
    fn gemv_to(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, stride: usize) {
        let wide = m.k == OUTS;
        assert!(wide || m.k == H);
        let th = if wide { G_OUT } else { HG };
        if m.kq != 0 { return self.main.launch(if wide { self.kt.d_mulk_4096 } else { self.kt.d_mulk_2048 }[t - 1], (groups(m.n, 4), 1), th, &MulK { w: m.w, x, y, rows: stride as i32, n: m.n as i32, fmt: m.fmt() }); }
        let k = match (wide, m.q8()) { (false, true) => self.kt.d_head, (false, false) => self.kt.d_mul_2048, (true, true) => self.kt.d_mulq_4096, (true, false) => self.kt.d_mul_4096 };
        self.main.launch(k[t - 1], (groups(m.n, 4), 1), th, &Mul { w: m.w, s: m.s, x, y, rows: stride as i32, scale: m.scale });
    }
    /// The same for a prompt, f16.
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, stride: usize) {
        let (g, rows) = hip::tiles(t, m.n);
        if m.kq != 0 { return self.main.launch(self.k.p_mul_k, g, 128, &PMulK { w: m.w, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, stride: stride as i32, fmt: m.fmt(), rows: rows as i32 }); }
        self.main.launch(if m.q8() { self.k.p_mul_q8 } else { self.k.p_mul }, g, 128, &PMul { w: m.w, s: m.s, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, stride: stride as i32, scale: m.scale, rows: rows as i32 });
    }
    /// The projection at the start of a layer's first half, matrix by matrix: what each gives follows what the one before gave.
    fn project<'a>(&self, all: impl Iterator<Item = &'a Mat>, n: usize, stride: usize, prompt: bool) {
        let (sc, mut at) = (&self.sc, 0);
        for m in all.filter(|m| m.w != 0) {
            if prompt { self.gemm(m, sc.xa, sc.proj + (at * 2) as Ptr, n, stride); } else { self.gemv_to(m, sc.xa, sc.proj + (at * 4) as Ptr, n, stride); }
            at += m.n;
        }
        debug_assert!(at == stride);
    }
    /// The best tokens of `t` rows of logits, for a draw.
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups(n0 + inc * (t - 1), 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(self.k.t_hist, g, 256, &a);
            self.main.launch(self.k.t_pick, (1, t as u32), 32, &a);
        }
        self.main.launch(self.k.t_count, g, 256, &a);
        self.main.launch(self.k.t_emit, g, 256, &a);
    }
    /// Goes on in the stream of the tokens from `o` on: adds `e.u`, if there is one, and norms with `e.w` for what comes next, if anything does.
    fn next(&self, k: Kernel, o: usize, n: usize, e: NextA) { self.main.launch(k, (n as u32, 1), GH, &NextA { h: self.sc.h + (o * H * 4) as Ptr, eps: self.m.eps, ..e }); }
    /// The attention's arguments for tokens `row` to `row + t` of a projection whose numbers take `f` bytes; the first stands at `pos`.
    fn attn(&self, layer: usize, a: &Attn, row: usize, pos: usize, t: usize, f: usize) -> MiniA {
        let sc = &self.sc;
        let old = self.kv_end - self.kvb as Ptr + (layer * self.kv_layer) as Ptr;
        let w = Whole { y: sc.q + (row * QKV * 4) as Ptr, wq: a.nq, wk: a.nk, part: sc.apart, dots: sc.dots, x: sc.o + (row * OUTS * f) as Ptr, old, step: -(self.kvb as i64), pos: pos as i32, window: 1 << 30, ring: KV_POS as i32, t: t as i32, parts: 1, first: i32::MAX, ..Whole::default() };
        MiniA { a: w, p: sc.proj + (row * PROJ * f) as Ptr, rot: self.m.rot, place: self.placed.0, placed: self.placed.1, shift: self.placed.2, eps: self.m.eps, pad: 0 }
    }
    /// The states with the current one first: kernels count round RING of them, the engine may have fewer.
    fn states_from_here(&self) -> [Ptr; RING] { std::array::from_fn(|j| self.state[(self.ring + j) % self.states]) }
    /// A live conversation: what was heard or seen takes its places among the words.
    fn not_words(&self) {
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        for &(row, from, n) in &self.near.instead { self.main.launch(self.k.d_copy, (groups(n * H * 4, 4096), 1), 256, &Cp { dst: self.sc.h + (row * H * 4) as Ptr, src: from }); }
    }
    /// The 40 layers for `n` tokens; their final hidden states, the input of the output matrix, land in sc.xa.
    fn graph(&self, ids: Ptr, pos: usize, n: usize, rows: Option<&Rows>) {
        debug_assert!(rows.is_none(), "see `shares`");
        let m = self.m.clone();
        let (k, kt, mk, s, sc) = (self.k, self.kt, self.near.k, self.main, &self.sc);
        let (step, eps, i, tn) = (self.step, m.eps, n - 1, n as u32);
        // a pass that goes past a length where the attention's unit changes is cut there, so that a token's result does not depend on its pass
        let spans = cut(&[(0, n, pos, 0)]);
        self.stamp("between passes");
        s.launch(mk.words, (tn, 1), (H / 32) as u32, &WordA { table: m.words, ids, h: sc.h });
        self.not_words();
        self.next(mk.d_next, 0, n, NextA { w: m.blocks[0].norm, x: sc.xa, ..NextA::default() });
        let mut gi = 0;
        for (b, blk) in m.blocks.iter().enumerate() {
            self.hand_over(b);
            match &blk.mixer {
                Mixer::Gdn(g) => {
                    self.project([&g.proj, &g.ba].into_iter().chain(&g.rest), n, GDIM, false);
                    s.launch(mk.d_gdn, (NV, 1), 256, &GdnA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.states_from_here(), c: (gi * CONV) as u64, s: (GDNS * CONV + gi * SSM) as u64, ring: 0, t: n as i32, eps });
                    self.gemv(&g.out, sc.o, sc.um, n);
                    self.stamp("linear attention");
                    gi += 1;
                }
                Mixer::Attn(a) => {
                    self.project(a.proj.iter(), n, PROJ, false);
                    for &(row, t, at, _) in &spans {
                        let (u0, parts) = units(at, t, true);
                        let mut x = self.attn(b / 4, a, row, at, t, 4);
                        (x.a.unit, x.a.u0, x.a.parts) = (unit(at, true) as i32, u0 as i32, parts as i32);
                        s.launch(mk.d_ready, (N_READY, t as u32), 256, &x);
                        s.launch(mk.d_attend, ((2 * parts) as u32, groups(t, dtokens())), 256, &x);
                        s.launch(mk.d_gated, (NA, t as u32), 256, &x);
                    }
                    self.gemv(&a.out, sc.o, sc.um, n);
                    self.stamp("attention");
                }
            }
            self.next(mk.d_next, 0, n, NextA { u: sc.um, w: blk.ffn_norm, x: sc.lat, ..NextA::default() });
            let q = &blk.moe;
            let (seq, mail) = (seq_of(step, b), p(self.mails) + (b * VT * MAIL) as Ptr);
            s.launch(kt.d_ffn_a[i], (N_ONE + 2 * tn, 1), HG, &FfnAA { router: q.router.w, sh: q.s1.w, gate: q.gate, x: sc.lat, logits: sc.logits, sy: sc.sy, sg: sc.sg, rscale: q.router.scale, sscale: q.s1.scale, mail });
            let r = RouteA { logits: sc.logits, x: 0, table: self.table + (b * EXPERTS * 4) as Ptr, route: sc.route, mail, seq, batch: tn };
            let f = FfnA { arena: self.arena, route: sc.route, x: sc.lat, ey: sc.ey, sh: q.s2.w, sy: sc.sy, sg: sc.sg, us: sc.us, part: sc.part, scale: q.s2.scale, kind: q.kind };
            if let Some(h) = self.share {
                s.launch(k.d_route_share, (tn, 1), 32, &RouteShareA { r, cpu: h.cpu, gpu: h.gpu, begin: h.begin });
                let f = FfnBothA { f, ram: h.ram };
                s.launch(k.d_ffn1_both, (tn * N_X1, 1), GH, &f);
                s.launch(kt.d_ffn2_both[i], (N_S2 + tn * N_X2, 1), (XM / 4) as u32, &f);
            } else {
                s.launch(k.d_route, (tn, 1), 32, &r);
                s.launch(k.d_ffn1, (tn * N_X1, 1), GH, &f);
                s.launch(kt.d_ffn2[i], (N_S2 + tn * N_X2, 1), (XM / 4) as u32, &f);
            }
            self.stamp("experts");
            self.next(mk.d_next_moe, 0, n, NextA { u: sc.us, w: m.blocks.get(b + 1).map_or(m.norm, |x| x.norm), x: sc.xa, route: sc.route, part: sc.part, flag: p(self.reply_flags) + (b * 64) as Ptr, cpu: p(self.replies) + (b * VT * XO * 4) as Ptr, seq, ..NextA::default() });
            self.stamp("waiting for the CPU, sum");
        }
    }
    /// After a chunk of the prompt: the final hidden states of all its tokens go to sc.xa, FP32.
    fn hidden(&self, t: usize) { self.next(self.near.k.d_next, 0, t, NextA { w: self.m.norm, x: self.sc.xa, ..NextA::default() }); }
    /// Reads a chunk.
    fn chunk(&mut self, ids: &[u32]) {
        let m = self.m.clone();
        let (t, pos, k, mk, s, eps) = (ids.len(), self.tokens.len(), self.k, self.near.k, self.main, m.eps);
        let host0 = Instant::now();
        for (i, &id) in ids.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(id) }; }
        // a picture's marks are words of their own
        for (at, p) in &self.pictures {
            let Some(cells) = p.canvas.as_ref().map(|c| &c.cells) else { continue }; // a recording has none
            for x in pos.max(*at)..(pos + t).min(at + cells.len()) { if cells[x - at].mark != 0 { unsafe { *self.h_ids.add(x - pos) = cells[x - at].mark }; } }
        }
        for &(i, w) in &self.near.marks { unsafe { *self.h_ids.add(i) = w }; }
        self.place_tokens(ids);
        s.launch(mk.words, (t as u32, 1), (H / 32) as u32, &WordA { table: m.words, ids: p(self.h_ids), h: self.sc.h });
        self.not_words();
        for (at, p) in &self.pictures {
            for (first, had, n) in p.runs() {
                let (from, to) = (pos.max(at + first), (pos + t).min(at + first + n));
                if from >= to { continue; }
                s.sync(); // what the reader saw takes the place of the words
                s.copy_h2d(self.sc.h + ((from - pos) * H * 4) as Ptr, p.seen().expect("read before the prompt")[(had + from - at - first) * H..].as_ptr() as _, (to - from) * H * 4);
            }
        }
        if !self.pictures.is_empty() { s.sync(); }
        self.flush();
        let ring0 = self.ring;
        let subs: Vec<(usize, usize)> = (0..t).step_by(SUB).map(|o| (o, SUB.min(t - o))).collect();
        let mut gi = 0;
        for (b, blk) in m.blocks.iter().enumerate() {
            self.report_layer(b, m.blocks.len(), t);
            let sc = &self.sc;
            for (j, &(o, n)) in subs.iter().enumerate() {
                self.next(mk.p_next, o, n, NextA { w: blk.norm, x: sc.xa, ..NextA::default() });
                self.stamp("norms");
                match &blk.mixer {
                    Mixer::Gdn(g) => {
                        self.project([&g.proj, &g.ba].into_iter().chain(&g.rest), n, GDIM, true);
                        self.stamp("linear attention, projection");
                        let (from, to) = (self.state[(ring0 + j) % self.states], self.state[(ring0 + j + 1) % self.states]);
                        let (c, z) = ((gi * CONV) as Ptr, (GDNS * CONV + gi * SSM) as Ptr);
                        let a = PGdn { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: from + c, conv_out: to + c, ssm_in: from + z, ssm_out: to + z, o: sc.o, prep: sc.inter, t: n as i32, eps };
                        s.launch(k.p_conv, ((GCONV / 256) as u32, groups(n, CONV_T)), 256, &a);
                        s.launch(k.p_gdn_blocks, (NV, groups(n, 16)), 32, &a);
                        s.launch(k.p_gdn_scan, (NV, 8), 32, &a);
                        s.launch(mk.p_gdn_norm, (NV, n as u32), 32, &a);
                        self.stamp("linear attention, recurrence");
                        self.gemm(&g.out, sc.o, sc.um, n, H);
                        self.stamp("linear attention, output");
                    }
                    Mixer::Attn(a) => {
                        self.project(a.proj.iter(), n, PROJ, true);
                        self.stamp("attention, projection");
                        s.launch(mk.p_ready, (N_READY, n as u32), 256, &self.attn(b / 4, a, 0, pos + o, n, 2));
                        for i in (0..n).step_by(PBATCH) {
                            let c = PBATCH.min(n - i);
                            let mut x = self.attn(b / 4, a, i, pos + o + i, c, 2);
                            x.a.parts = PPARTS as i32;
                            s.launch(mk.p_attend, (2 * groups(c, PTOKENS), PPARTS as u32), 256, &x);
                            s.launch(mk.p_gated, (NA, c as u32), 256, &x);
                        }
                        self.stamp("attention, look-up");
                        self.gemm(&a.out, sc.o, sc.um, n, H);
                        self.stamp("attention, output");
                    }
                }
                self.next(mk.p_next, o, n, NextA { u: sc.um, w: blk.ffn_norm, x: sc.lat + (o * H * 2) as Ptr, ..NextA::default() });
                self.stamp("norms");
            }
            if matches!(blk.mixer, Mixer::Gdn(_)) { gi += 1; }
            let q = &blk.moe;
            s.launch(k.p_router, (groups(EXPERTS, 128), groups(t, 128)), 128, &PFirst { w: q.router.w, x: sc.lat, y: sc.logits, t: t as i32, scale: q.router.scale });
            s.launch(k.p_route, (t as u32, 1), 32, &PRoute { logits: sc.logits, ids: p(self.h_route), wts: p(self.h_wts) });
            self.lat_to_ram(t);
            self.stamp("router, route");
            let seq = self.signal();
            self.flush();
            let sc = &self.sc;
            s.launch(k.p_shared1, (groups(2 * XM, 128), groups(t, 128)), 128, &PFirst { w: q.s1.w, x: sc.lat, y: sc.inter, t: t as i32, scale: q.s1.scale });
            self.gemm(&q.s2, sc.inter, sc.us, t, H);
            self.stamp("shared expert");
            self.flush();
            let cpu = self.experts(b, t, seq);
            self.stamp("waiting for the CPU's experts");
            let sc = &self.sc;
            self.next(mk.p_next_moe, 0, t, NextA { u: sc.us, part: sc.part, cpu: if cpu { p(self.h_cpu) } else { 0 }, wts: p(self.h_wts), on: p(self.h_on), input: sc.lat, gate: q.gate, ..NextA::default() });
            self.stamp("sum");
            if b % 8 == 7 { self.flush(); }
        }
        self.ring = (ring0 + subs.len()) % self.states;
        (self.placed.0, self.placed.1) = (0, 0); // what follows is text
        let t1 = Instant::now();
        s.sync();
        self.times[4] += t1.elapsed().as_secs_f64();
        self.report_stamps(t, host0.elapsed().as_secs_f64());
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        self.push_table(&g.0);
    }
}
