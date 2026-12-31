// From sound tokens to a mel spectrogram: a conformer (six layers at 25 steps a second, four at 50) says what each frame should be about, and a diffusion
// transformer (16 layers, five steps, each with and without that) draws the frames. Both hear the voice of a recording first, whose keys and values are
// in a file, ready made. Beyond those they remember the last two seconds.
use super::*;

const D: usize = 512;
const HEADS: usize = 8;
const LOW: usize = 6; // layers at the rate of the tokens
const HIGH: usize = 4;
const DEEP: usize = 16; // layers of the diffusion
const STEPS: usize = 5; // the recording's keys and values are there for five steps and no other number
const PAST: usize = 100; // frames remembered beyond the recording
pub(super) const MELS: usize = 80;
const ZERO: usize = 64; // the row of distance 0 among the distances

/// Which slots of keys and values are in use, in the order the kernels are to see them.
pub(crate) struct Slots { prompt: usize, past: usize, recent: Vec<i32>, free: Vec<i32> }
impl Slots {
    /// `fresh`: most tokens at a time.
    pub fn new(prompt: usize, past: usize, fresh: usize) -> Slots { Slots { prompt, past, recent: vec![], free: (prompt as i32..(prompt + past + fresh) as i32).rev().collect() } }
    pub fn all(prompt: usize, past: usize, fresh: usize) -> usize { prompt + past + fresh }
    pub fn reset(&mut self) { self.free.append(&mut self.recent); self.free.sort_unstable_by(|a, b| b.cmp(a)); }
    /// Room for `n` tokens, and everything they see, in the order of time: the recording, what is remembered, they themselves. What nobody will see
    /// again is free for the next ones.
    pub fn in_time(&mut self, n: usize) -> Vec<i32> {
        let new: Vec<i32> = (0..n).map(|_| self.free.pop().expect("a slot")).collect();
        let see = (0..self.prompt as i32).chain(self.recent.iter().copied()).chain(new.iter().copied()).collect();
        self.recent.extend(new);
        let over = self.recent.len().saturating_sub(self.past);
        self.free.extend(self.recent.drain(..over));
        see
    }
    /// The same in the order the diffusion was trained with: the newest stretch, the ones before it, the recording. The first of those are remembered.
    pub fn newest_first(&mut self, n: usize) -> Vec<i32> {
        let mut new: Vec<i32> = (0..n).map(|_| self.free.pop().expect("a slot")).collect();
        new.append(&mut self.recent);
        let see = new.iter().copied().chain(0..self.prompt as i32).collect();
        if new.len() > self.past { self.free.extend(new.drain(self.past..)); }
        self.recent = new;
        see
    }
}

struct Conf { attn: Ptr, qkv: (Ptr, Ptr), u: Ptr, dist: Ptr, out: (Ptr, Ptr), ff: Ptr, w1: (Ptr, Ptr), w2: (Ptr, Ptr) }
struct Dit { qkv: (Ptr, Ptr), nq: Ptr, nk: Ptr, proj: (Ptr, Ptr), c1: (Ptr, Ptr), cn: Ptr, c2: (Ptr, Ptr), fc1: (Ptr, Ptr), fc2: (Ptr, Ptr) }
#[repr(C)] #[derive(Clone, Copy)] struct Step { x: Ptr, mu: Ptr, spk: Ptr, d: Ptr, input: Ptr, t: i32, dt: f32 }

pub struct Flow {
    pub(crate) card: Card, mail: Mail,
    words: Vec<f32>, embed: ((Ptr, Ptr), Ptr), ahead: [(Ptr, Ptr); 2], low: Vec<Conf>, up: (Ptr, Ptr), up_embed: ((Ptr, Ptr), Ptr), after: Ptr, to_mu: (Ptr, Ptr),
    into: (Ptr, Ptr), deep: Vec<Dit>, last: (Ptr, Ptr), shifts: Ptr, last_shifts: Ptr, spk: Ptr, times: [f32; STEPS + 1],
    /// frames of the recording
    prompt: usize, slots: [Slots; 3], places: [Ptr; 3], kv: [Ptr; 2], kv_deep: Ptr,
    /// what the convolutions need from before: as it was after the recording, and now. The diffusion has two that take turns.
    first: Ptr, now: Ptr, deep_first: Ptr, deep_now: [Ptr; 2], turn: usize,
    x: Ptr, h: Ptr, q: Ptr, o: Ptr, w: Ptr, input: Ptr, d: Ptr, pub mu: Ptr, /// the frames that `window` made, 80 numbers each
    pub mel: Ptr, seen: usize, noise: Vec<f32>,
}
unsafe impl Send for Flow {}
/// Floats of the conformer's history: two steps before the look ahead, two before the rate doubles.
const HISTORY: usize = 4 * D;
/// Of the diffusion's: for each step, layer and convolution two stretches of two frames.
const DEEP_HISTORY: usize = STEPS * DEEP * 2 * 2 * 2 * D;

impl Flow {
    pub fn load(files: &Files, card: Card, v: &mut Vram) -> Result<Flow, String> {
        let s = card.s;
        let (ge, gf, gx, gp) = (Gguf::open(&files.encoder)?, Gguf::open(&files.flow)?, Gguf::open(&files.extra)?, Gguf::open(&files.prompt)?);
        let mut scratch = Vram::new(); // for what is only needed here
        // the recording
        let t = gp.tensor("prompt_cache.estimator_att_cache")?.dims.clone();
        if t.len() != 4 || t[0] != 128 || t[2] != HEADS * DEEP * STEPS || t[3] != 2 || t[1] % 2 != 0 || t[1] == 0 || t[1] > 600 { return Err(format!("{}: a voice for {STEPS} steps was expected, found {t:?}", files.prompt.display())); }
        let prompt = t[1];
        let mut l = Loader { g: &ge, s, v };
        let distances = ZERO + Slots::all(prompt, PAST, FRAMES);
        let table: Vec<f32> = (0..distances).flat_map(|r| { let d = r as f64 - ZERO as f64; (0..D / 2).flat_map(move |k| { let a = d * (-(10000f64.ln() / D as f64) * (2 * k) as f64).exp(); [a.sin() as f32, a.cos() as f32] }) }).collect();
        let table = Loader { g: &ge, s, v: &mut scratch }.up(&table);
        let mut conf = |l: &mut Loader, n: String| -> Result<Conf, String> {
            let a = format!("{n}.self_attn");
            let mut u = l.floats(&format!("{a}.pos_bias_u"), &[64, HEADS])?;
            u.extend(l.floats(&format!("{a}.pos_bias_v"), &[64, HEADS])?);
            let (w, dist) = (Loader { g: l.g, s, v: &mut scratch }.put(&format!("{a}.linear_pos.weight"), &[D, D])?, l.v.get(distances * D * 4));
            card.mul(Mul { w, x: table, y: dist, n: distances as i32, k: D as i32, rows: D as i32, ..Mul::default() });
            Ok(Conf { attn: l.norm(&format!("{n}.norm_mha"), D)?, qkv: l.several(&["q", "k", "v"].map(|c| format!("{a}.linear_{c}")), D, D)?, u: l.up(&u), dist, out: l.pair(&format!("{a}.linear_out"), D, D)?,
                ff: l.norm(&format!("{n}.norm_ff"), D)?, w1: l.pair(&format!("{n}.feed_forward.w_1"), D, 2048)?, w2: l.pair(&format!("{n}.feed_forward.w_2"), 2048, D)? })
        };
        let mut low = vec![];
        for i in 0..LOW { low.push(conf(&mut l, format!("encoders.{i}"))?); }
        for i in 0..HIGH { low.push(conf(&mut l, format!("up_encoders.{i}"))?); }
        let embed = (l.pair("embed.out.0", D, D)?, l.norm("embed.out.1", D)?);
        let ahead = [l.conv("pre_lookahead_layer.conv1", 4, D, D)?, l.conv("pre_lookahead_layer.conv2", 3, D, D)?];
        let up = l.conv("up_layer.conv", 5, D, D)?;
        let up_embed = (l.pair("up_embed.out.0", D, D)?, l.norm("up_embed.out.1", D)?);
        let after = l.norm("after_norm", D)?;
        s.sync();

        let mut l = Loader { g: &gx, s, v: l.v };
        let words = l.floats("input_embedding.weight", &[D, 6561])?;
        let to_mu = l.pair("encoder_proj", D, MELS)?;
        let mut spk = gp.floats("prompt_cache.spk_cb")?;
        if spk.len() != 192 { return Err("the voice has another size".into()); }
        let len = (spk.iter().map(|x| *x as f64 * *x as f64).sum::<f64>() + 1e-12).sqrt();
        spk.iter_mut().for_each(|x| *x = (*x as f64 / len) as f32);
        let (w, b) = (l.floats("spk_embed_affine_layer.weight", &[192, MELS])?, l.floats("spk_embed_affine_layer.bias", &[MELS])?);
        let spk: Vec<f32> = (0..MELS).map(|o| (b[o] as f64 + (0..192).map(|i| w[o * 192 + i] as f64 * spk[i] as f64).sum::<f64>()) as f32).collect();
        let spk = l.up(&spk);

        // How far each step of the diffusion shifts and scales is always the same: only that stays on the card, not the 37 million numbers it comes from.
        let times: [f32; STEPS + 1] = std::array::from_fn(|i| (1.0 - (i as f64 / STEPS as f64 * 0.5 * std::f64::consts::PI).cos()) as f32);
        let mut l = Loader { g: &gf, s, v: l.v };
        let mut deep = vec![];
        let (shifts, last_shifts) = (l.v.get(STEPS * DEEP * 9 * D * 4), l.v.get(STEPS * 2 * D * 4));
        {
            let mut t = Loader { g: &gf, s, v: &mut scratch };
            let waves: Vec<f32> = (0..STEPS).flat_map(|i| { let at = (1.0 - (i as f64 / STEPS as f64 * 0.5 * std::f64::consts::PI).cos()) * 1000.0; let a = move |k: usize| at * (-(10000f64.ln()) * k as f64 / 128.0).exp(); (0..128).map(move |k| a(k).cos() as f32).chain((0..128).map(move |k| a(k).sin() as f32)) }).collect();
            let (c0, c1, c2, one) = (t.up(&waves), t.v.get(STEPS * D * 4), t.v.get(STEPS * D * 4), t.v.get(STEPS * 9 * D * 4));
            let (a, b) = (t.pair("estimator.t_embedder.mlp.0", 256, D)?, t.pair("estimator.t_embedder.mlp.2", D, D)?);
            let m = |w: (Ptr, Ptr), x: Ptr, y: Ptr, k: usize, rows: usize, act: i32| card.mul(Mul { w: w.0, b: w.1, x, y, n: STEPS as i32, k: k as i32, rows: rows as i32, act, ..Mul::default() });
            m(a, c0, c1, 256, D, SILU);
            m(b, c1, c2, D, D, SILU);
            for i in 0..DEEP {
                let w = t.pair(&format!("estimator.blocks.{i}.adaLN_modulation.1"), D, 9 * D)?;
                m(w, c2, one, D, 9 * D, PLAIN);
                for j in 0..STEPS { card.moved(f(one, j * 9 * D), f(shifts, (j * DEEP + i) * 9 * D), 9 * D, 1.0); }
            }
            let w = t.pair("estimator.final_layer.adaLN_modulation.1", D, 2 * D)?;
            m(w, c2, last_shifts, D, 2 * D, PLAIN);
            s.sync();
        }
        let into = l.pair("estimator.in_proj", 320, D)?;
        for i in 0..DEEP {
            let n = |x: &str| format!("estimator.blocks.{i}.{x}");
            deep.push(Dit { qkv: l.several(&["q", "k", "v"].map(|c| n(&format!("attn.to_{c}"))), D, D)?, nq: l.norm(&n("attn.q_norm"), 64)?, nk: l.norm(&n("attn.k_norm"), 64)?, proj: l.pair(&n("attn.proj"), D, D)?,
                c1: l.conv(&n("conv.block.1"), 3, D, D)?, cn: l.norm(&n("conv.block.3"), D)?, c2: l.conv(&n("conv.block.6"), 3, D, D)?, fc1: l.pair(&n("mlp.fc1"), D, 2048)?, fc2: l.pair(&n("mlp.fc2"), 2048, D)? });
        }
        let last = l.pair("estimator.final_layer.linear", D, MELS)?;

        // the recording's keys and values, each in the slots its numbers name
        let l = Loader { g: &gp, s, v: l.v };
        let (half, all) = (Slots::all(prompt / 2, PAST / 2, WINDOW), Slots::all(prompt, PAST, FRAMES));
        let kv = [l.v.get(LOW * HEADS * half * 128 * 4), l.v.get(HIGH * HEADS * all * 128 * 4)];
        let a = l.floats("prompt_cache.conformer_att_cache", &[128, prompt, HEADS, LOW + HIGH])?;
        for i in 0..LOW + HIGH {
            let (n, slots, to) = if i < LOW { (prompt / 2, half, f(kv[0], i * HEADS * half * 128)) } else { (prompt, all, f(kv[1], (i - LOW) * HEADS * all * 128)) };
            for h in 0..HEADS { s.copy_h2d(f(to, h * slots * 128), a[(i * HEADS + h) * prompt * 128..].as_ptr() as _, n * 128 * 4); }
        }
        s.sync();
        let kv_deep = l.v.get(2 * STEPS * DEEP * HEADS * all * 128 * 4);
        let a = l.floats("prompt_cache.estimator_att_cache", &t)?;
        for i in 0..2 * STEPS * DEEP * HEADS { s.copy_h2d(f(kv_deep, i * all * 128), a[i * prompt * 128..].as_ptr() as _, prompt * 128 * 4); }
        s.sync();
        let c = l.floats("prompt_cache.conformer_cnn_cache", &[D, 6])?;
        if c[2 * D..3 * D] != c[3 * D..4 * D] || c[4 * D..5 * D] != c[5 * D..] { return Err("the voice's history has another order than expected".into()); }
        let first = [&c[..3 * D], &c[4 * D..5 * D]].concat(); // the steps before the rate doubled, once each
        let c = l.floats("prompt_cache.estimator_cnn_cache", &[2 * D, 2, STEPS * DEEP, 2])?;
        let mut order = vec![0f32; DEEP_HISTORY];
        for b in 0..2 { for j in 0..STEPS * DEEP { for t in 0..2 { for w in 0..2 { let from = ((b * STEPS * DEEP + j) * 2 + t) * 2 * D + w * D; order[(((j * 2 + w) * 2 + b) * 2 + t) * D..][..D].copy_from_slice(&c[from..from + D]); } } } }
        let mut l = l;
        let (first, now, deep_first, deep_now) = (l.up(&first), l.v.get(HISTORY * 4), l.up(&order), [l.v.get(DEEP_HISTORY * 4), l.v.get(DEEP_HISTORY * 4)]);
        let mut dice = Dice::new(42);
        let noise = (0..(prompt + PAST + FRAMES) * MELS).map(|_| dice.normal()).collect();
        let v = l.v;
        let mut flow = Flow {
            card, mail: Mail::new(4 << 20), words, embed, ahead, low, up, up_embed, after, to_mu, into, deep, last, shifts, last_shifts, spk, times, prompt, kv, kv_deep, first, now, deep_first, deep_now, turn: 0, seen: 0, noise,
            slots: [Slots::new(prompt / 2, PAST / 2, WINDOW), Slots::new(prompt, PAST, FRAMES), Slots::new(prompt, PAST, FRAMES)], places: [v.get(all * 4), v.get(all * 4), v.get(all * 4)],
            x: v.get(2 * FRAMES * D * 4), h: v.get(2 * (FRAMES + 4) * D * 4), q: v.get(2 * FRAMES * 3 * D * 4), o: v.get(2 * (FRAMES + 4) * D * 4), w: v.get(2 * FRAMES * 2048 * 4), input: v.get(2 * FRAMES * 320 * 4), d: v.get(2 * FRAMES * MELS * 4), mu: v.get(FRAMES * MELS * 4), mel: v.get(FRAMES * MELS * 4),
        };
        flow.begin();
        s.sync();
        let used = scratch.total;
        scratch.free();
        debug_assert!(used > 0);
        Ok(flow)
    }
    /// Forgets all that was said: the next window comes right after the recording.
    pub fn begin(&mut self) {
        self.slots.iter_mut().for_each(Slots::reset);
        self.card.moved(self.first, self.now, HISTORY, 1.0);
        self.card.moved(self.deep_first, self.deep_now[0], DEEP_HISTORY, 1.0);
        (self.turn, self.seen) = (0, self.prompt);
    }
    /// The frames of a window: two for each token, but for the last three tokens, unless nothing follows (`last`). They land in `mel`.
    /// `noise`: what the diffusion begins with, frame after frame; None: its own. Returns how many frames there are.
    pub fn window(&mut self, tokens: &[u16], last: bool, noise: Option<&[f32]>) -> Result<usize, String> {
        let least = if last { 1 } else { AHEAD + 2 }; // the look ahead needs two steps
        if tokens.len() < least || tokens.len() > WINDOW { return Err(format!("a window of {} sound tokens", tokens.len())); }
        if let Some(t) = tokens.iter().find(|t| **t as usize >= self.words.len() / D) { return Err(format!("{t} is not a sound token")); }
        self.mail.begin();
        self.conformer(tokens, last);
        let t = 2 * (tokens.len() - if last { 0 } else { AHEAD });
        // The noise of a place depends on how much is remembered, as at the authors': once the memory is full, every window begins with the same.
        let at = self.seen * MELS;
        let own = self.noise[at..at + t * MELS].to_vec();
        self.seen = (self.seen + t).min(self.prompt + PAST);
        let noise = noise.unwrap_or(&own);
        assert!(noise.len() == t * MELS);
        self.mail.send(&self.card.s, self.mel, noise);
        self.diffusion(t);
        Ok(t)
    }
    fn conformer(&mut self, tokens: &[u16], last: bool) {
        let (c, n) = (self.card, tokens.len());
        let e: Vec<f32> = tokens.iter().flat_map(|t| &self.words[*t as usize * D..][..D]).copied().collect();
        self.mail.send(&c.s, self.h, &e);
        // x and o have two steps of history before them
        let (x, o) = (self.x, f(self.o, 2 * D));
        let root = (D as f32).sqrt();
        c.mul(Mul { w: self.embed.0 .0, b: self.embed.0 .1, x: self.h, y: self.w, n: n as i32, k: D as i32, rows: D as i32, ..Mul::default() });
        c.norm(n, Norm { x: self.w, y: x, w: self.embed.1, b: f(self.embed.1, D), n: D as i32, eps: 1e-5, times: root, ..Norm::default() });
        let t = if last { c.s.zero(f(x, n * D), AHEAD * D * 4); n } else { n - AHEAD };
        let conv = Conv { c: D as i32, rows: D as i32, ..Conv::new() };
        c.moved(self.now, self.o, 2 * D, 1.0);
        c.conv(Conv { w: self.ahead[0].0, b: self.ahead[0].1, x, y: o, n: t as i32, ks: 4, slope: 0.01, ..conv });
        c.moved(f(o, (t - 2.min(t)) * D), f(self.now, (2 - 2.min(t)) * D), 2.min(t) * D, 1.0);
        c.conv(Conv { w: self.ahead[1].0, b: self.ahead[1].1, x: o, y: self.w, add: x, n: t as i32, ks: 3, left: 2, ..conv });
        c.moved(self.w, x, t * D, 1.0);
        let see = self.slots[0].in_time(t);
        self.mail.send(&c.s, self.places[0], &see);
        for i in 0..LOW { self.layer(i, t, see.len()); }
        // twice the rate: every step twice, then a convolution over five
        c.moved(f(self.now, 2 * D), self.o, 2 * D, 1.0);
        c.moved(x, o, t * D, 1.0);
        c.moved(f(self.o, t * D), f(self.now, 2 * D), 2 * D, 1.0); // the last two of what is there with the history
        let t = 2 * t;
        c.conv(Conv { w: self.up.0, b: self.up.1, x: o, y: self.h, n: t as i32, ks: 5, left: 4, up: 2, ..conv });
        c.mul(Mul { w: self.up_embed.0 .0, b: self.up_embed.0 .1, x: self.h, y: self.w, n: t as i32, k: D as i32, rows: D as i32, ..Mul::default() });
        c.norm(t, Norm { x: self.w, y: x, w: self.up_embed.1, b: f(self.up_embed.1, D), n: D as i32, eps: 1e-5, times: root, ..Norm::default() });
        let see = self.slots[1].in_time(t);
        self.mail.send(&c.s, self.places[1], &see);
        for i in LOW..LOW + HIGH { self.layer(i, t, see.len()); }
        c.norm(t, Norm { x, y: self.h, w: self.after, b: f(self.after, D), n: D as i32, eps: 1e-5, ..Norm::default() });
        c.mul(Mul { w: self.to_mu.0, b: self.to_mu.1, x: self.h, y: self.mu, n: t as i32, k: D as i32, rows: MELS as i32, ..Mul::default() });
    }
    fn layer(&self, i: usize, n: usize, keys: usize) {
        let (c, l, x) = (self.card, &self.low[i], self.x);
        let high = (i >= LOW) as usize;
        let slots = Slots::all(self.prompt / (2 - high), PAST / (2 - high), FRAMES / (2 - high));
        let mul = Mul { n: n as i32, k: D as i32, rows: D as i32, ..Mul::default() };
        c.norm(n, Norm { x, y: self.h, w: l.attn, b: f(l.attn, D), n: D as i32, eps: 1e-12, ..Norm::default() });
        c.mul(Mul { w: l.qkv.0, b: l.qkv.1, x: self.h, y: self.q, rows: 3 * D as i32, ..mul });
        let a = Look { qkv: self.q, kv: f(self.kv[high], (i - high * LOW) * HEADS * slots * 128), place: f(self.places[high], keys - n), y: self.o, u: l.u, p: l.dist, n: n as i32, seg: n as i32, heads: HEADS as i32, slots: slots as i32, keys: keys as i32, zero: ZERO as i32, ..Look::default() };
        c.s.launch(c.k.keys, (n as u32, HEADS as u32), 64, &a);
        c.s.launch(c.k.look, (n as u32, HEADS as u32), 256, &Look { place: self.places[high], ..a });
        c.mul(Mul { w: l.out.0, b: l.out.1, x: self.o, y: x, gate: c.ones, ..mul });
        c.norm(n, Norm { x, y: self.h, w: l.ff, b: f(l.ff, D), n: D as i32, eps: 1e-12, ..Norm::default() });
        c.mul(Mul { w: l.w1.0, b: l.w1.1, x: self.h, y: self.w, rows: 2048, act: SILU, ..mul });
        c.mul(Mul { w: l.w2.0, b: l.w2.1, x: self.w, y: x, k: 2048, gate: c.ones, ..mul });
    }
    fn diffusion(&mut self, t: usize) {
        let c = self.card;
        let see = self.slots[2].newest_first(t);
        self.mail.send(&c.s, self.places[2], &see);
        let slots = Slots::all(self.prompt, PAST, FRAMES);
        let (n, x) = (2 * t, self.x);
        let (h, y) = (f(self.h, 2 * D), f(self.o, 2 * D)); // with two frames of history before each stretch
        let (had, keep) = (self.deep_now[self.turn], self.deep_now[1 - self.turn]);
        let mul = Mul { n: n as i32, k: D as i32, rows: D as i32, ..Mul::default() };
        for i in 0..STEPS {
            let step = Step { x: self.mel, mu: self.mu, spk: self.spk, d: self.d, input: self.input, t: t as i32, dt: self.times[i + 1] - self.times[i] };
            c.s.launch(c.k.begin, (t as u32, 2), 256, &step);
            c.mul(Mul { w: self.into.0, b: self.into.1, x: self.input, y: x, k: 320, ..mul });
            for (j, l) in self.deep.iter().enumerate() {
                let m = |k: usize| f(self.shifts, ((i * DEEP + j) * 9 + k) * D);
                let norm = |s: usize| Norm { x, y: h, shift: m(s), scale: m(s + 1), n: D as i32, seg: t as i32, eps: 1e-6, ..Norm::default() };
                let old = |w: usize| (f(had, ((i * DEEP + j) * 2 + w) * 4 * D), f(keep, ((i * DEEP + j) * 2 + w) * 4 * D));
                c.norm(n, norm(0));
                c.mul(Mul { w: l.qkv.0, b: l.qkv.1, x: h, y: self.q, rows: 3 * D as i32, ..mul });
                let a = Look { qkv: self.q, kv: f(self.kv_deep, (i * DEEP + j) * HEADS * slots * 128), place: self.places[2], y: self.o, nq: l.nq, nk: l.nk, plane: (STEPS * DEEP * HEADS * slots * 128) as i64, n: n as i32, seg: t as i32, heads: HEADS as i32, slots: slots as i32, keys: see.len() as i32, ..Look::default() };
                c.s.launch(c.k.keys, (n as u32, HEADS as u32), 64, &a);
                c.s.launch(c.k.look, (n as u32, HEADS as u32), 256, &a);
                c.mul(Mul { w: l.proj.0, b: l.proj.1, x: self.o, y: x, gate: m(2), ..mul });
                let (a, b) = old(0);
                c.norm(n, Norm { gap: 2, had: a, keep: b, ..norm(6) });
                let three = Mul { k: 3 * D as i32, xs: D as i32, seg: t as i32, gap: 2, ..mul };
                c.mul(Mul { w: l.c1.0, b: l.c1.1, x: self.h, y: self.w, ..three });
                let (a, b) = old(1);
                c.norm(n, Norm { x: self.w, y, w: l.cn, b: f(l.cn, D), n: D as i32, seg: t as i32, gap: 2, how: MISH, eps: 1e-5, had: a, keep: b, ..Norm::default() });
                c.mul(Mul { w: l.c2.0, b: l.c2.1, x: self.o, y: x, gate: m(8), ..three });
                c.norm(n, norm(3));
                c.mul(Mul { w: l.fc1.0, b: l.fc1.1, x: h, y: self.w, rows: 2048, act: GELU, ..mul });
                c.mul(Mul { w: l.fc2.0, b: l.fc2.1, x: self.w, y: x, k: 2048, gate: m(5), ..mul });
            }
            let m = f(self.last_shifts, i * 2 * D);
            c.norm(n, Norm { x, y: h, shift: m, scale: f(m, D), n: D as i32, eps: 1e-6, ..Norm::default() });
            c.mul(Mul { w: self.last.0, b: self.last.1, x: h, y: self.d, rows: MELS as i32, ..mul });
            c.s.launch(c.k.step, (t as u32, 1), 80, &step);
        }
        self.turn = 1 - self.turn;
    }
}

#[test] fn slots_are_never_moved() {
    // the authors' order: a list from which the middle is cut; here the same tokens in slots that stay
    let (prompt, past) = (6, 10);
    let (mut a, mut b) = (Slots::new(prompt, past, 5), Slots::new(prompt, past, 5));
    let (mut la, mut lb): (Vec<i32>, Vec<i32>) = ((0..6).collect(), (0..6).collect());
    let (mut ca, mut cb) = (vec![0; 21], vec![0; 21]); // whose token lies in a slot
    for i in 0..6 { (ca[i], cb[i]) = (i as i32, i as i32); }
    let mut id = 6;
    for n in [5, 5, 3, 5, 1, 2, 5, 5, 5, 4] {
        let new: Vec<i32> = (id..id + n).collect();
        id += n;
        la.extend(&new);
        let s = a.in_time(n as usize);
        for (x, t) in s[s.len() - n as usize..].iter().zip(&new) { ca[*x as usize] = *t; }
        assert_eq!(s.iter().map(|x| ca[*x as usize]).collect::<Vec<_>>(), la);
        if la.len() > prompt + past { la = [&la[..prompt], &la[la.len() - past..]].concat(); }
        lb = [&new[..], &lb].concat();
        let s = b.newest_first(n as usize);
        for (x, t) in s.iter().zip(&new) { cb[*x as usize] = *t; }
        assert_eq!(s.iter().map(|x| cb[*x as usize]).collect::<Vec<_>>(), lb);
        if lb.len() > prompt + past { lb = [&lb[..past], &lb[lb.len() - prompt..]].concat(); }
    }
    a.reset();
    assert_eq!(a.in_time(2), [0, 1, 2, 3, 4, 5, 6, 7]);
}
