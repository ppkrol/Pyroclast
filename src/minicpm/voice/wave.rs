// From a mel spectrogram to sound: the pitch of every frame, nine harmonics and noise as the source, and three stages of convolutions that shape it (8, 5
// and 3 times as many steps), whose last result is a spectrum of 9 parts every 4 samples. Everything only looks a little ahead: 3 frames for the pitch and
// 5 for the rest. So the sound can follow the frames as they come, with 31 frames of what was before.
use super::*;

const MELS: usize = 80;
const PITCH_AHEAD: usize = 3;
const PITCH_PAST: usize = 8;
const SHAPE_AHEAD: usize = 5;
const SHAPE_PAST: usize = 31;
/// Most frames that are looked at in one go: those kept, and a window's.
const KEPT: usize = PITCH_AHEAD + SHAPE_AHEAD + SHAPE_PAST;
const MOST: usize = KEPT + FRAMES;
const SPEC: usize = 24; // 9 real parts and 9 imaginary ones, filled up
const PAD: usize = 64; // rows of nothing before each buffer: more than any convolution looks back
const WIDEST: usize = 512;
const STAGES: [(usize, usize, usize, usize, usize, usize); 3] = [(8, 256, 16, 15, 30, 7), (5, 128, 11, 3, 6, 7), (3, 64, 7, 1, 1, 11)]; // times, channels, upsampling's kernel, stride and kernel for the source, its block's kernel

type Pair = (Ptr, Ptr);
struct Block { ks: usize, first: [Pair; 3], second: [Pair; 3], alpha: [Ptr; 6] }
struct Stage { up: Pair, source: Pair, own: Block, branches: [Block; 3] }
#[repr(C)] #[derive(Clone, Copy)] struct Wide { from: Ptr, to: Ptr, n: i32, all: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Pitch { x: Ptr, w: Ptr, phase: Ptr, cyc: Ptr, f0: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Source { cyc: Ptr, f0: Ptr, noise: Ptr, w: Ptr, y: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Window { x: Ptr, y: Ptr, n: i32, frames: i32, per: i32, out: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Snake { x: Ptr, y: Ptr, alpha: Ptr, n: i32, per: i32 }

pub struct Wave {
    pub(crate) card: Card, mail: Mail, dice: Dice,
    pitch: Vec<Pair>, classify: Ptr, linear: Ptr, pre: Pair, stages: Vec<Stage>, post: Pair,
    phase: Ptr, cyc: Ptr, f0: Ptr, noise: Ptr, deep: [Ptr; 2],
    /// frames and source samples that are still needed; two buffers each, as what is kept moves to the front
    mel: [Ptr; 2], source: [Ptr; 2], turn: usize,
    spec: Ptr, x: Ptr, t: Ptr, y: Ptr, r: [Ptr; 2], sum: Ptr, pcm: Ptr,
    /// frames received; frames whose source is there; frames said; the first frames in the buffers
    got: usize, sung: usize, said: usize, mel0: usize, source0: usize, /// what the pitch was, for tests
    pub pitches: Option<Vec<f32>>,
}
unsafe impl Send for Wave {}

impl Wave {
    pub fn load(file: &Path, card: Card, v: &mut Vram) -> Result<Wave, String> {
        let g = Gguf::open(file)?;
        for (k, want) in [("nsf_alpha", 0.1), ("nsf_sigma", 0.003), ("nsf_voiced_threshold", 10.0), ("lrelu_slope", 0.1), ("audio_limit", 0.99)] {
            match g.meta.get(&format!("causal_hift.{k}")) { Some(gguf::Value::Float(x)) if (*x - want).abs() < 1e-6 => {} x => return Err(format!("causal_hift.{k} is {x:?}, not {want}")) }
        }
        let mut l = Loader { g: &g, s: card.s, v };
        let mut pitch = vec![];
        for i in 0..5 {
            let (n, ks, c) = (format!("f0_predictor.condnet.{}", 2 * i), if i == 0 { 4 } else { 3 }, if i == 0 { MELS } else { 512 });
            let wide = |v: Vec<f32>| v.into_iter().map(|x| x as f64).collect::<Vec<_>>();
            let (w, b) = (wide(l.kernel(&n, ks, c, 512)?), wide(l.floats(&format!("{n}.bias"), &[512])?));
            pitch.push((l.up(&w), l.up(&b)));
        }
        let mut c = l.floats("f0_predictor.classifier.weight", &[512, 1])?;
        c.extend(l.floats("f0_predictor.classifier.bias", &[1])?);
        let classify = l.up(&c.into_iter().map(|x| x as f64).collect::<Vec<_>>());
        let mut c = l.floats("m_source.l_linear.weight", &[9, 1])?;
        c.extend(l.floats("m_source.l_linear.bias", &[1])?);
        let linear = l.up(&c);
        let pre = l.conv("conv_pre", 5, MELS, 512)?;
        let block = |l: &mut Loader, n: String, c: usize, ks: usize| -> Result<Block, String> {
            let (mut first, mut second, mut alpha) = ([(0, 0); 3], [(0, 0); 3], [0; 6]);
            for i in 0..3 {
                first[i] = l.conv(&format!("{n}.convs1.{i}"), ks, c, c)?;
                second[i] = l.conv(&format!("{n}.convs2.{i}"), ks, c, c)?;
                for w in 0..2 { alpha[2 * i + w] = l.put(&format!("{n}.activations{}.{i}.alpha", w + 1), &[c])?; }
            }
            Ok(Block { ks, first, second, alpha })
        };
        let mut stages = vec![];
        for (i, &(_, c, ks, _, down, own)) in STAGES.iter().enumerate() {
            let up = l.conv(&format!("ups.{i}"), ks, 2 * c, c)?;
            let source = l.conv(&format!("source_downs.{i}"), down, 18, c)?;
            let own = block(&mut l, format!("source_resblocks.{i}"), c, own)?;
            let mut b = vec![];
            for (j, ks) in [3, 7, 11].into_iter().enumerate() { b.push(block(&mut l, format!("resblocks.{}", 3 * i + j), c, ks)?); }
            stages.push(Stage { up, source, own, branches: b.try_into().ok().unwrap() });
        }
        let post = l.conv("conv_post", 7, 64, 18)?;
        // buffers with rows of nothing before them, which no kernel ever writes to
        let steps = [(MOST, 512), (MOST * 8, 256), (MOST * 40, 128), (MOST * 120 + 2, 64)].iter().map(|x| x.0 * x.1).max().unwrap();
        let s = card.s;
        let mut room = |floats: usize, wide: usize| { let n = (PAD * WIDEST + floats) * 4 * wide; let p = v.get(n); s.zero(p, n); p + (PAD * WIDEST * 4 * wide) as Ptr };
        let mut w = Wave {
            card, mail: Mail::new((FRAMES + PITCH_AHEAD) * HOP * 9 * 4 + (1 << 16)), dice: Dice::new(7), pitch, classify, linear, pre, stages, post,
            deep: [room(MOST * 512, 2), room(MOST * 512, 2)], mel: [room((MOST + 8) * MELS, 1), room((MOST + 8) * MELS, 1)], source: [room(MOST * HOP, 1), room(MOST * HOP, 1)], spec: room((MOST * 120 + 9) * SPEC, 1),
            x: room(steps + 64, 1), t: room(steps, 1), y: room(steps, 1), r: [room(steps, 1), room(steps, 1)], sum: room(steps, 1), pcm: room(MOST * HOP, 1), noise: room((FRAMES + PITCH_AHEAD) * HOP * 9, 1), f0: room(MOST, 1), cyc: room(MOST * 9, 2), phase: room(9, 2),
            turn: 0, got: 0, sung: 0, said: 0, mel0: 0, source0: 0, pitches: None,
        };
        w.begin();
        s.sync();
        Ok(w)
    }
    /// Forgets all that was said.
    pub fn begin(&mut self) {
        self.card.s.zero(self.phase, 9 * 8);
        (self.got, self.sung, self.said, self.mel0, self.source0) = (0, 0, 0, 0, 0);
        self.dice = Dice::new(7);
    }
    /// The sound that `n` more frames (at `mel` on the card) bring; with `last` all that is left. `noise`: nine numbers from 0 to 1 per sample of the source
    /// that is made now, None: its own.
    pub fn go_on(&mut self, mel: Ptr, n: usize, last: bool, noise: Option<&[f32]>) -> Vec<f32> {
        assert!(n <= FRAMES);
        let c = self.card;
        let (from, to) = (self.turn, 1 - self.turn);
        if n > 0 { c.moved(mel, f(self.mel[from], (self.got - self.mel0) * MELS), n * MELS, 1.0); }
        self.got += n;
        let sung = self.sung.max(self.got.saturating_sub(if last { 0 } else { PITCH_AHEAD }));
        let said = self.said.max(sung.saturating_sub(if last { 0 } else { SHAPE_AHEAD }));
        if sung > self.sung { self.sing(from, sung, noise); }
        let new = (said - self.said) * HOP;
        let first = self.said.saturating_sub(SHAPE_PAST);
        if new > 0 { self.shape(f(self.mel[from], (first - self.mel0) * MELS), f(self.source[from], (first - self.source0) * HOP), sung - first, last); }
        // what the next frames need
        let keep = said.saturating_sub(SHAPE_PAST).min(sung.saturating_sub(PITCH_PAST)).max(self.mel0);
        let keep_source = said.saturating_sub(SHAPE_PAST).max(self.source0);
        c.moved(f(self.mel[from], (keep - self.mel0) * MELS), self.mel[to], (self.got - keep) * MELS, 1.0);
        c.moved(f(self.source[from], (keep_source - self.source0) * HOP), self.source[to], (sung - keep_source) * HOP, 1.0);
        let skip = (self.said - first) * HOP;
        (self.turn, self.sung, self.said, self.mel0, self.source0) = (to, sung, said, keep, keep_source);
        if new == 0 { c.s.sync(); self.mail.begin(); return vec![]; }
        self.mail.fetch(&c.s, f(self.pcm, skip), new).to_vec()
    }
    /// The source of the frames up to `to`.
    fn sing(&mut self, b: usize, to: usize, noise: Option<&[f32]>) {
        let c = self.card;
        let first = self.sung.saturating_sub(PITCH_PAST);
        let (have, new) = (self.got - first, to - self.sung);
        // the first convolution looks three frames ahead; behind the last frame there is nothing
        let n = to - first;
        c.s.launch(c.k.wide, (groups((n + PITCH_AHEAD) * MELS, 4096), 1), 256, &Wide { from: f(self.mel[b], (first - self.mel0) * MELS), to: self.deep[0], n: (have.min(n + PITCH_AHEAD) * MELS) as i32, all: ((n + PITCH_AHEAD) * MELS) as i32 });
        for (i, p) in self.pitch.iter().enumerate() {
            let a = Conv { w: p.0, b: p.1, x: self.deep[i % 2], y: self.deep[1 - i % 2], n: n as i32, c: if i == 0 { MELS } else { 512 } as i32, rows: 512, ks: if i == 0 { 4 } else { 3 }, left: if i == 0 { 0 } else { 2 }, elu: 1, ..Conv::new() };
            c.s.launch(c.k.conv_f64, (groups(n, 2), 512 / 64), 64, &a);
        }
        let old = self.sung - first;
        c.s.launch(c.k.pitch, (1, 1), 64, &Pitch { x: self.deep[1] + (old * 512 * 8) as Ptr, w: self.classify, phase: self.phase, cyc: self.cyc, f0: self.f0, n: new as i32 });
        let samples = new * HOP * 9;
        match noise { Some(z) => { assert!(z.len() == samples); self.mail.send(&c.s, self.noise, z); } None => { let z: Vec<f32> = (0..samples).map(|_| self.dice.even()).collect(); self.mail.send(&c.s, self.noise, &z); } }
        c.s.launch(c.k.source, (new as u32, 1), 240, &Source { cyc: self.cyc, f0: self.f0, noise: self.noise, w: self.linear, y: f(self.source[b], (self.sung - self.source0) * HOP), n: new as i32 });
        if self.pitches.is_some() {
            c.s.sync();
            let mut v = vec![0f32; new];
            c.s.copy_d2h(v.as_mut_ptr() as _, self.f0, new * 4);
            c.s.sync();
            self.pitches.as_mut().unwrap().extend(v);
        }
    }
    /// `x` + what a block of three pairs of convolutions makes of it, in `out`; `third`: a third of it, on top of what is there if `more`.
    fn block(&self, k: &Block, x: Ptr, n: usize, c: usize, (out, third, more): (Ptr, bool, bool)) {
        let (card, mut from) = (self.card, x);
        for i in 0..3 {
            card.s.launch(card.k.snake, (groups(n * c, 4096), 1), 256, &Snake { x: from, y: self.t, alpha: k.alpha[2 * i], n: n as i32, per: c as i32 });
            let dil = 2 * i + 1;
            let a = Conv { n: n as i32, c: c as i32, rows: c as i32, ks: k.ks as i32, ..Conv::new() };
            card.conv(Conv { w: k.first[i].0, b: k.first[i].1, x: self.t, y: self.y, alpha: k.alpha[2 * i + 1], dil: dil as i32, left: ((k.ks - 1) * dil) as i32, ..a });
            let to = if i == 2 { out } else { self.r[i % 2] };
            card.conv(Conv { w: k.second[i].0, b: k.second[i].1, x: self.y, y: to, add: from, left: k.ks as i32 - 1, scale: if third && i == 2 { 1.0 / 3.0 } else { 1.0 }, more: (more && i == 2) as i32, ..a });
            from = to;
        }
    }
    /// The sound of `t` frames, without the last five unless nothing follows, in `pcm`.
    fn shape(&self, mel: Ptr, source: Ptr, t: usize, last: bool) {
        let c = self.card;
        assert!(t <= MOST);
        let t1 = if last { t } else { t - 4 };
        let mut n = t1;
        let frames = t1 * 120 + 1;
        c.s.launch(c.k.windows, (groups(frames, 8), 1), 192, &Window { x: source, y: self.spec, n: (t * HOP) as i32, frames: frames as i32, per: SPEC as i32, out: 0 });
        // behind the last frame there is nothing; what lies there may be from before
        if last { c.s.zero(f(mel, t * MELS), 4 * MELS * 4); }
        c.conv(Conv { w: self.pre.0, b: self.pre.1, x: mel, y: self.t, n: n as i32, c: MELS as i32, rows: 512, ks: 5, slope: 0.1, ..Conv::new() });
        for (i, (st, &(times, ch, ks, stride, down, _))) in self.stages.iter().zip(&STAGES).enumerate() {
            n *= times;
            // the last stage begins with its second step once more
            let y = if i == 2 { f(self.x, ch) } else { self.x };
            c.conv(Conv { w: st.up.0, b: st.up.1, x: self.t, y, n: n as i32, c: 2 * ch as i32, rows: ch as i32, ks: ks as i32, left: ks as i32 - 1, up: times as i32, ..Conv::new() });
            if i == 2 { c.moved(f(y, ch), self.x, ch, 1.0); n += 1; }
            c.conv(Conv { w: st.source.0, b: st.source.1, x: self.spec, y: self.sum, n: n as i32, c: SPEC as i32, rows: ch as i32, ks: down as i32, stride: stride as i32, left: stride as i32 - 1, ..Conv::new() });
            // the source's block ends on top of the frames' own
            self.block(&st.own, self.sum, n, ch, (self.x, false, true));
            for (j, b) in st.branches.iter().enumerate() { self.block(b, self.x, n, ch, (self.sum, true, j > 0)); }
            c.moved(self.sum, self.t, n * ch, if i == 2 { 0.01 } else { 0.1 });
        }
        c.conv(Conv { w: self.post.0, b: self.post.1, x: self.t, y: self.x, n: n as i32, c: 64, rows: 18, ks: 7, left: 6, ..Conv::new() });
        let out = t1 * HOP;
        c.s.launch(c.k.sound, (groups(out, 256), 1), 256, &Window { x: self.x, y: self.pcm, n: 0, frames: n as i32, per: 18, out: out as i32 });
    }
}
