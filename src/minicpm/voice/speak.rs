// The small Llama: 20 layers of 768 numbers that turn words into sound tokens. It gets the answer ten words at a time. For each word it hears the word
// itself plus what the language model thought at it; then a mark, and it speaks until it has said them. What it said before stays in its memory, so the
// next ten words go on in the same breath. Its weights are f16, as in the file, everything else is FP32 but the keys and values.
use super::*;

const W: usize = 768;
const HEADS: usize = 12;
const LAYERS: usize = 20;
const FF: usize = 3072;
const THOUGHT: usize = 2048; // numbers of the language model's
/// Places in its memory: 160 seconds of speech, words included.
pub const PLACES: usize = 4096;
/// Sound tokens, and the one that says it is done with these words.
pub const SOUNDS: usize = 6562;
pub const DONE: u16 = SOUNDS as u16 - 1;
const SPEAK: u32 = 248100; // <|tts_bos|>: now speak
const OVER: u32 = 248101; // <|tts_eos|>: no more words follow
/// Words it gets at a time.
pub const WORDS: usize = 10;
/// Sound tokens in a second.
pub const PER_SECOND: usize = 25;
const MOST: usize = 32; // tokens per pass

struct Layer { attn: Ptr, qkv: Ptr, out: Ptr, ff: Ptr, wide: Ptr, down: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Cond { word: Ptr, v: Ptr, y: Ptr, n: i32 }

/// How a sound token is drawn; the authors' values.
#[derive(Clone, Copy)]
pub struct Draw { pub temp: f32, pub top_p: f32, pub top_k: usize, pub again: f32, pub window: usize }
impl Default for Draw { fn default() -> Draw { Draw { temp: 0.8, top_p: 0.85, top_k: 25, again: 1.05, window: 16 } } }

pub struct Speaker {
    pub(crate) card: Card, mail: Mail, words: Vec<u8>, sounds: Vec<u8>, layers: Vec<Layer>, norm: Ptr, head: Ptr, think: [(Ptr, Ptr); 2],
    kv: Ptr, x: Ptr, h: Ptr, q: Ptr, o: Ptr, w: Ptr, thoughts: Ptr, word: Ptr, logits: Ptr,
    pos: usize, said: Vec<u16>, dice: Dice, pub draw: Draw, /// for comparisons: always the likeliest sound
    pub sure: bool,
}
unsafe impl Send for Speaker {}

impl Speaker {
    pub fn load(file: &Path, card: Card, v: &mut Vram) -> Result<Speaker, String> {
        let g = Gguf::open(file)?;
        for (k, want) in [("block_count", LAYERS), ("embedding_length", W), ("feed_forward_length", FF), ("attention.head_count", HEADS), ("attention.head_count_kv", HEADS), ("context_length", PLACES)] {
            if g.int(&format!("llama.{k}")) != Some(want as i64) { return Err(format!("{}: llama.{k} is not {want}", file.display())); }
        }
        let table = |name: &str, n: usize| -> Result<Vec<u8>, String> {
            let t = g.tensor(name)?;
            if t.ty != gguf::F16 || t.dims != [W, n] { return Err(format!("{name}: expected {W} x {n} in f16")); }
            Ok(g.read(t, 0, t.count(), &mut Aligned::new())?.to_vec())
        };
        let (words, sounds) = (table("emb_text.weight", 248144)?, table("emb_code.0.weight", SOUNDS)?);
        let mut l = Loader { g: &g, s: card.s, v };
        let mut layers = vec![];
        for i in 0..LAYERS {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            layers.push(Layer { attn: l.put(&n("attn_norm"), &[W])?, qkv: l.half(&[n("attn_q"), n("attn_k"), n("attn_v")], W, W)?, out: l.half(&[n("attn_output")], W, W)?, ff: l.put(&n("ffn_norm"), &[W])?, wide: l.half(&[n("ffn_gate"), n("ffn_up")], W, FF)?, down: l.half(&[n("ffn_down")], FF, W)? });
        }
        let (norm, head) = (l.put("output_norm.weight", &[W])?, l.half(&["head_code.0.weight".into()], W, SOUNDS)?);
        let think = [(l.half(&["projector_semantic.linear1.weight".into()], THOUGHT, W)?, l.put("projector_semantic.linear1.bias", &[W])?), (l.half(&["projector_semantic.linear2.weight".into()], W, W)?, l.put("projector_semantic.linear2.bias", &[W])?)];
        let v = l.v;
        Ok(Speaker { card, mail: Mail::new(1 << 20), words, sounds, layers, norm, head, think, kv: v.get(LAYERS * HEADS * PLACES * 128 * 2), x: v.get(MOST * W * 4), h: v.get(MOST * W * 4), q: v.get(MOST * 3 * W * 4), o: v.get(MOST * W * 4), w: v.get(MOST * FF * 4),
            thoughts: v.get(MOST * THOUGHT * 4), word: v.get(MOST * W * 4), logits: v.get(SOUNDS * 4), pos: 0, said: vec![], dice: Dice::new(0), draw: Draw::default(), sure: false })
    }
    /// A new answer.
    pub fn begin(&mut self, seed: u64) { (self.pos, self.dice) = (0, Dice::new(seed)); self.said.clear(); }
    fn row(table: &[u8], i: usize) -> impl Iterator<Item = f32> + '_ { table[i * W * 2..(i + 1) * W * 2].chunks_exact(2).map(|c| gguf::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))) }
    fn mul(&self, n: usize, w: Ptr, x: Ptr, y: Ptr, k: usize, rows: usize, a: Mul) {
        let (kernel, per) = if n == 1 { (self.card.k.mul_half1, 1) } else { (self.card.k.mul_half, 8) };
        self.card.s.launch(kernel, (groups(n, per), groups(rows, 256)), 256, &Mul { w, x, y, n: n as i32, k: k as i32, xs: k as i32, rows: rows as i32, seg: n as i32, ..a });
    }
    /// Puts the `n` tokens in `x` through all layers. The scores for what comes after the last one land in `logits`.
    fn pass(&mut self, n: usize) {
        assert!(n <= MOST && self.pos + n <= PLACES);
        let (c, x) = (self.card, self.x);
        let sum = Mul { gate: c.ones, ..Mul::default() };
        let norm = |x: Ptr, w: Ptr, n: usize| c.norm(n, Norm { x, y: self.h, w, n: W as i32, how: RMS, eps: 1e-6, ..Norm::default() });
        for (i, l) in self.layers.iter().enumerate() {
            norm(x, l.attn, n);
            self.mul(n, l.qkv, self.h, self.q, W, 3 * W, Mul::default());
            let a = Look { qkv: self.q, kv: self.kv + (i * HEADS * PLACES * 128 * 2) as Ptr, y: self.o, n: n as i32, seg: n as i32, heads: HEADS as i32, slots: PLACES as i32, pos: self.pos as i32, ..Look::default() };
            c.s.launch(c.k.keys_half, (n as u32, HEADS as u32), 64, &a);
            c.s.launch(c.k.look_half, (n as u32, HEADS as u32), 256, &a);
            self.mul(n, l.out, self.o, x, W, W, sum);
            norm(x, l.ff, n);
            self.mul(n, l.wide, self.h, self.w, W, FF, Mul { act: SILU, glu: 1, ..Mul::default() });
            self.mul(n, l.down, self.w, x, FF, W, sum);
        }
        norm(f(x, (n - 1) * W), self.norm, 1);
        self.mul(1, self.head, self.h, self.logits, W, SOUNDS, Mul::default());
        self.pos += n;
    }
    /// Hears words: `thoughts` says where on the card the language model's last hidden state at each of them lies. Afterwards it is about to speak.
    pub fn hear(&mut self, ids: &[u32], thoughts: &[Ptr], last: bool) -> Result<&[f32], String> {
        assert!(ids.len() == thoughts.len());
        if ids.len() + 2 > MOST { return Err(format!("{} words at a time are too many", ids.len())); }
        if let Some(t) = ids.iter().find(|t| **t as usize >= self.words.len() / W / 2) { return Err(format!("the voice does not know token {t}")); }
        let (c, n) = (self.card, ids.len());
        if n > 0 {
            for (i, t) in thoughts.iter().enumerate() { c.moved(*t, f(self.thoughts, i * THOUGHT), THOUGHT, 1.0); }
            self.mul(n, self.think[0].0, self.thoughts, self.h, THOUGHT, W, Mul { b: self.think[0].1, act: RELU, ..Mul::default() });
            self.mul(n, self.think[1].0, self.h, self.o, W, W, Mul { b: self.think[1].1, ..Mul::default() });
            let e: Vec<f32> = ids.iter().flat_map(|t| Self::row(&self.words, *t as usize)).collect();
            self.mail.send(&c.s, self.word, &e);
            c.s.launch(c.k.cond, (n as u32, 1), 256, &Cond { word: self.word, v: self.o, y: self.x, n: W as i32 });
        }
        let marks: &[u32] = if last { &[OVER, SPEAK] } else { &[SPEAK] };
        let e: Vec<f32> = marks.iter().flat_map(|t| Self::row(&self.words, *t as usize)).collect();
        self.mail.send(&c.s, f(self.x, n * W), &e);
        self.pass(n + marks.len());
        Ok(self.mail.fetch(&c.s, self.logits, SOUNDS))
    }
    /// Has said this, and what may follow.
    pub fn after(&mut self, sound: u16) -> &[f32] {
        let e: Vec<f32> = Self::row(&self.sounds, sound as usize).collect();
        self.mail.send(&self.card.s, self.x, &e);
        self.pass(1);
        self.mail.fetch(&self.card.s, self.logits, SOUNDS)
    }
    /// Says the words of a second of a live conversation: up to 25 sound tokens, and exactly as many in the middle of an answer (`whole`). As the authors do
    /// it there, each second is drawn by itself: without cuts, the first token without regard to what was said, and the others only to this second's.
    pub fn second(&mut self, ids: &[u32], thoughts: &[Ptr], last: bool, whole: bool) -> Result<Vec<u16>, String> {
        if self.pos + ids.len() + 2 + PER_SECOND > PLACES { self.pos = 0; }
        let draw = Draw { top_p: 1.0, top_k: SOUNDS, ..self.draw };
        let mut said: Vec<u16> = vec![];
        let mut l = self.hear(ids, thoughts, last)?.to_vec();
        loop {
            if whole { l[DONE as usize] = f32::NEG_INFINITY; }
            let next = if self.sure { best(&l, &said, &draw) } else { pick(&l, &said, &draw, self.dice.even()) };
            if next == DONE { return Ok(said); }
            said.push(next);
            if said.len() == PER_SECOND && last { return Ok(said); }
            l = self.after(next).to_vec();
            if said.len() == PER_SECOND { return Ok(said); }
        }
    }
    /// Says these words: `out` gets each sound token and answers whether to go on. Returns whether it was allowed to end.
    pub fn text(&mut self, ids: &[u32], thoughts: &[Ptr], last: bool, out: &mut dyn FnMut(u16) -> bool) -> Result<bool, String> {
        // Now and then it does not find its end, and repeats itself. The authors allow 30 sound tokens per word, twice what slow speech takes.
        let most = (ids.len() * 30).clamp(75, 500);
        if self.pos + ids.len() + 2 + most > PLACES { self.pos = 0; } // it goes on without a memory of what it said
        let draw = self.draw;
        let mut next = { let l = self.hear(ids, thoughts, last)?.to_vec(); pick(&l, &self.said, &draw, self.dice.even()) };
        for i in 0..most {
            if next == DONE { return Ok(true); }
            self.said.push(next);
            if !out(next) { return Ok(false); }
            let l = self.after(next).to_vec();
            if i + 1 < most { next = pick(&l, &self.said, &draw, self.dice.even()); }
        }
        Ok(true)
    }
}
/// The scores by the temperature, with less for what was said lately.
fn weighed(scores: &[f32], said: &[u16], d: &Draw) -> Vec<f32> {
    let mut l: Vec<f32> = scores.iter().map(|x| x / d.temp).collect();
    let near = &said[said.len().saturating_sub(d.window)..];
    for (i, t) in near.iter().enumerate() {
        if near[..i].contains(t) { continue; }
        let f = d.again.powi(near.iter().filter(|x| *x == t).count() as i32);
        let x = &mut l[*t as usize];
        *x = if *x < 0.0 { *x * f } else { *x / f };
    }
    l
}
/// The likeliest sound.
fn best(scores: &[f32], said: &[u16], d: &Draw) -> u16 { let l = weighed(scores, said, d); (0..l.len()).rev().max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u16 }
/// Draws a sound token as the authors do: the scores by the temperature; then, but for the very first token, less for what was said lately, the likeliest
/// that make up `top_p`, and of those `top_k`, at least three.
pub fn pick(scores: &[f32], said: &[u16], d: &Draw, u: f32) -> u16 {
    let l = weighed(scores, said, d);
    let mut order: Vec<u16> = (0..l.len() as u16).collect();
    if !said.is_empty() {
        let better = |a: &u16, b: &u16| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b));
        if d.top_k < order.len() { order.select_nth_unstable_by(d.top_k, better); order.truncate(d.top_k); }
        order.sort_unstable_by(better);
        let best = l[order[0] as usize];
        let all: f64 = l.iter().map(|x| ((x - best) as f64).exp()).sum();
        let mut above = 0.0;
        let keep = order.iter().take_while(|t| { let stays = 1.0 - above / all > 1.0 - d.top_p as f64; above += ((l[**t as usize] - best) as f64).exp(); stays }).count();
        order.truncate(keep.max(3));
    }
    let best = order.iter().map(|t| l[*t as usize]).fold(f32::MIN, f32::max);
    let p: Vec<f64> = order.iter().map(|t| ((l[*t as usize] - best) as f64).exp()).collect();
    let mut left = u as f64 * p.iter().sum::<f64>();
    for (t, p) in order.iter().zip(&p) { left -= p; if left < 0.0 { return *t; } }
    order[p.iter().rposition(|p| *p > 0.0).unwrap_or(0)]
}

#[cfg(test)] const PLAIN_DRAW: Draw = Draw { temp: 1.0, top_p: 0.85, top_k: 25, again: 1.05, window: 16 };
#[test] fn the_first_sound_is_drawn_from_all() {
    let l = vec![0f32; 100];
    let seen: std::collections::HashSet<u16> = (0..1000).map(|i| pick(&l, &[], &PLAIN_DRAW, (i as f32 + 0.5) / 1000.0)).collect();
    assert_eq!(seen.len(), 100);
}
#[test] fn later_ones_from_the_likeliest() {
    // chances 0.5, 0.3, 0.1, 0.06, 0.04: the third still begins below 0.85, the fourth does not
    let l: Vec<f32> = [0.06f32, 0.5, 0.04, 0.3, 0.1].iter().map(|p| p.ln()).collect();
    let seen = |d: &Draw| (0..1000).map(|i| pick(&l, &[9999], d, (i as f32 + 0.5) / 1000.0)).collect::<std::collections::BTreeSet<u16>>().into_iter().collect::<Vec<_>>();
    // 9999 is no token here; the window must not reach it
    let d = Draw { window: 0, ..PLAIN_DRAW };
    assert_eq!(seen(&d), [1, 3, 4]);
    assert_eq!(seen(&Draw { top_p: 0.1, ..d }), [1, 3, 4], "at least three");
    assert_eq!(seen(&Draw { top_p: 0.95, ..d }), [0, 1, 3, 4]);
    assert_eq!(seen(&Draw { top_p: 0.95, top_k: 3, ..d }), [1, 3, 4]);
}
#[test] fn what_was_said_lately_is_less_likely() {
    let d = Draw { top_k: 1, again: 2.0, ..PLAIN_DRAW };
    let l = [3.0f32, 2.0, 1.0, 0.5];
    // top_k 1 still leaves three by top_p's rule only if they are there: here one is left
    assert_eq!(pick(&l, &[3], &d, 0.0), 0);
    assert_eq!(pick(&l, &[0], &d, 0.0), 1); // 3 / 2 < 2
    assert_eq!(pick(&l, &[0, 1, 1], &d, 0.0), 0); // 1.5 against 0.5
    let mut far = vec![0u16]; far.extend([3; 16]);
    assert_eq!(pick(&l, &far, &d, 0.0), 0, "17 back is forgotten");
    assert_eq!(pick(&[-1.0, -1.5, -9.0, -9.0], &[0], &d, 0.0), 1, "a score below nothing is made worse, not better");
}
