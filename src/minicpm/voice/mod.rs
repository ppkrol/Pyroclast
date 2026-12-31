// MiniCPM-o's voice: what it answers, said aloud. Three networks after one another, each in a file of its own here:
//   speak.rs  a small Llama that turns the words, and what the language model thought at each of them, into sound tokens, 25 a second
//   flow.rs   a conformer and a diffusion transformer that turn those into a mel spectrogram, 50 frames a second, in the voice of a recording
//   wave.rs   a vocoder that turns that into sound, 24,000 samples a second
// All of it stays on the card for as long as the program runs, and calculates on the engine's own stream, between the passes of the language model.
// Kernels: kernels/voice.cpp. Nothing here knows the language model, so `voice-test` runs without it.
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Kernel, Module, Ptr, Stream};
use crate::mem::Vram;
use std::path::{Path, PathBuf};

pub mod flow;
pub mod speak;
pub mod talk;
pub mod test;
pub mod wave;

/// Samples a second.
pub const RATE: usize = 24000;
/// Samples per frame of the spectrogram.
pub const HOP: usize = 480;
/// Sound tokens of a window, and how many of them are only there so that the ones before know what follows.
pub const WINDOW: usize = 28;
pub const AHEAD: usize = 3;
/// Most frames that come of a window.
pub const FRAMES: usize = 2 * WINDOW;

// ---------------------------------------------------------------- the kernels' arguments, as in kernels/voice.cpp
pub(crate) const PLAIN: i32 = 0;
pub(crate) const GELU: i32 = 1;
pub(crate) const SILU: i32 = 2;
pub(crate) const RELU: i32 = 3;
#[repr(C)] #[derive(Clone, Copy, Default)] pub(crate) struct Mul { pub w: Ptr, pub b: Ptr, pub x: Ptr, pub y: Ptr, pub gate: Ptr, pub n: i32, pub k: i32, pub rows: i32, pub xs: i32, pub seg: i32, pub gap: i32, pub act: i32, pub glu: i32 }
pub(crate) const LAYER: i32 = 0;
pub(crate) const RMS: i32 = 1;
pub(crate) const MISH: i32 = 2;
#[repr(C)] #[derive(Clone, Copy, Default)] pub(crate) struct Norm { pub x: Ptr, pub y: Ptr, pub w: Ptr, pub b: Ptr, pub shift: Ptr, pub scale: Ptr, pub n: i32, pub seg: i32, pub gap: i32, pub how: i32, pub eps: f32, pub times: f32, pub had: Ptr, pub keep: Ptr }
#[repr(C)] #[derive(Clone, Copy, Default)] pub(crate) struct Look { pub qkv: Ptr, pub kv: Ptr, pub place: Ptr, pub y: Ptr, pub nq: Ptr, pub nk: Ptr, pub u: Ptr, pub p: Ptr, pub plane: i64, pub n: i32, pub seg: i32, pub heads: i32, pub slots: i32, pub keys: i32, pub zero: i32, pub pos: i32, pub pad: i32 }
#[repr(C)] #[derive(Clone, Copy, Default)] pub(crate) struct Conv { pub w: Ptr, pub b: Ptr, pub x: Ptr, pub y: Ptr, pub alpha: Ptr, pub add: Ptr, pub n: i32, pub c: i32, pub rows: i32, pub ks: i32, pub stride: i32, pub dil: i32, pub left: i32, pub up: i32, pub slope: f32, pub scale: f32, pub more: i32, pub elu: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Move { from: Ptr, to: Ptr, n: i32, slope: f32 }

macro_rules! kernels { ($($f:ident = $n:literal),* $(,)?) => {
    #[derive(Clone, Copy)] pub(crate) struct Kernels { $(pub $f: Kernel),* }
    impl Kernels { fn new() -> Result<Kernels, String> { let m = Module::load(hip::gpu().voice())?; let k = Kernels { $($f: m.get($n)),* }; std::mem::forget(m); Ok(k) } }
} }
kernels! { mul = "o_mul", mul_half = "o_mul_half", mul_half1 = "o_mul_half1", norm = "o_norm", keys = "o_keys", keys_half = "o_keys_half", look = "o_look", look_half = "o_look_half", cond = "o_cond", begin = "o_begin", step = "o_step",
    moved = "o_move", wide = "o_wide", conv = "o_conv", conv_f64 = "o_conv_f64", snake = "o_snake", pitch = "o_pitch", source = "o_source", windows = "o_windows", sound = "o_sound" }

pub(crate) fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }
pub(crate) fn f(p: Ptr, floats: usize) -> Ptr { p + (floats * 4) as Ptr }

/// The stream with the kernels, and the launches that all parts share.
#[derive(Clone, Copy)]
pub(crate) struct Card { pub s: Stream, pub k: Kernels, /// 4096 ones, for residuals without a gate
    pub ones: Ptr }
impl Card {
    /// y = act(W x + b) for `n` rows of `k` numbers; a.gate: y += gate * that.
    pub fn mul(&self, a: Mul) {
        assert!(a.k % 8 == 0 && a.n > 0);
        let a = Mul { xs: if a.xs == 0 { a.k } else { a.xs }, seg: if a.seg == 0 { a.n } else { a.seg }, ..a };
        self.s.launch(self.k.mul, (groups(a.n as usize, 8), groups(a.rows as usize, 256)), 256, &a);
    }
    pub fn norm(&self, tokens: usize, a: Norm) {
        assert!(a.had == 0 || a.seg >= a.gap);
        self.s.launch(self.k.norm, (tokens as u32, 1), 256, &Norm { seg: if a.seg == 0 { tokens as i32 } else { a.seg }, times: if a.times == 0.0 { 1.0 } else { a.times }, ..a });
    }
    pub fn conv(&self, a: Conv) {
        assert!(a.c % 4 == 0 && a.n > 0);
        self.s.launch(self.k.conv, (groups(a.n as usize, 8), groups(a.rows as usize, 64)), 64, &a);
    }
    pub fn moved(&self, from: Ptr, to: Ptr, n: usize, slope: f32) { self.s.launch(self.k.moved, (groups(n, 4096), 1), 256, &Move { from, to, n: n as i32, slope }); }
}
impl Conv { pub fn new() -> Conv { Conv { stride: 1, dil: 1, up: 1, slope: 1.0, scale: 1.0, ..Conv::default() } } }

/// Page-locked RAM through which numbers travel to the card and back. What was put there must have arrived before it is used again: whoever begins a
/// round has waited for the stream.
pub(crate) struct Mail { p: *mut u8, size: usize, at: usize }
unsafe impl Send for Mail {}
impl Mail {
    pub fn new(size: usize) -> Mail { Mail { p: hip::host_alloc(size, false), size, at: 0 } }
    pub fn begin(&mut self) { self.at = 0; }
    pub fn send<T: Copy>(&mut self, s: &Stream, to: Ptr, v: &[T]) {
        let n = std::mem::size_of_val(v);
        assert!(self.at + n <= self.size, "more mail than there is room for");
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.p.add(self.at), n); s.copy_h2d(to, self.p.add(self.at), n); }
        self.at += n.next_multiple_of(64);
    }
    /// Waits for the stream.
    pub fn fetch(&mut self, s: &Stream, from: Ptr, floats: usize) -> &[f32] {
        assert!(floats * 4 <= self.size);
        s.sync(); // a copy may overtake the kernels before it, and what was sent has arrived
        s.copy_d2h(self.p, from, floats * 4);
        s.sync();
        self.at = 0;
        unsafe { std::slice::from_raw_parts(self.p as *const f32, floats) }
    }
}

/// Puts a file's numbers on the card.
pub(crate) struct Loader<'a> { pub g: &'a Gguf, pub s: Stream, pub v: &'a mut Vram }
impl Loader<'_> {
    pub fn floats(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>, String> {
        let t = self.g.tensor(name)?;
        let same = |d: &[usize]| d.iter().rev().skip_while(|x| **x == 1).copied().collect::<Vec<_>>();
        if same(&t.dims) != same(dims) { return Err(format!("{name}: expected {dims:?}, found {:?}", t.dims)); }
        self.g.floats(name)
    }
    pub fn up<T: Copy>(&mut self, v: &[T]) -> Ptr { let n = std::mem::size_of_val(v); let p = self.v.get(n); self.send(p, v); p }
    pub fn send<T: Copy>(&self, p: Ptr, v: &[T]) { self.s.copy_h2d(p, v.as_ptr() as _, std::mem::size_of_val(v)); self.s.sync(); }
    pub fn put(&mut self, name: &str, dims: &[usize]) -> Result<Ptr, String> { let v = self.floats(name, dims)?; Ok(self.up(&v)) }
    /// A matrix and what it adds.
    pub fn pair(&mut self, name: &str, k: usize, n: usize) -> Result<(Ptr, Ptr), String> { Ok((self.put(&format!("{name}.weight"), &[k, n])?, self.put(&format!("{name}.bias"), &[n])?)) }
    /// Several matrices with the same inputs, as one.
    pub fn several(&mut self, names: &[String], k: usize, n: usize) -> Result<(Ptr, Ptr), String> {
        let (mut w, mut b) = (vec![], vec![]);
        for x in names { w.extend(self.floats(&format!("{x}.weight"), &[k, n])?); b.extend(self.floats(&format!("{x}.bias"), &[n])?); }
        Ok((self.up(&w), self.up(&b)))
    }
    /// Weights then biases of a norm.
    pub fn norm(&mut self, name: &str, n: usize) -> Result<Ptr, String> { let mut v = self.floats(&format!("{name}.weight"), &[n])?; v.extend(self.floats(&format!("{name}.bias"), &[n])?); Ok(self.up(&v)) }
    /// A convolution's weights: for each output, step by step, all inputs side by side, filled up to a multiple of eight.
    pub fn kernel(&self, name: &str, ks: usize, c: usize, n: usize) -> Result<Vec<f32>, String> {
        let (v, wide) = (self.floats(&format!("{name}.weight"), &[ks, c, n])?, c.next_multiple_of(8));
        let mut w = vec![0f32; ks * wide * n];
        for o in 0..n { for i in 0..c { for j in 0..ks { w[(o * ks + j) * wide + i] = v[(o * c + i) * ks + j]; } } }
        Ok(w)
    }
    pub fn conv(&mut self, name: &str, ks: usize, c: usize, n: usize) -> Result<(Ptr, Ptr), String> { let w = self.kernel(name, ks, c, n)?; Ok((self.up(&w), self.put(&format!("{name}.bias"), &[n])?)) }
    /// A matrix in f16, as it is in the file.
    pub fn half(&mut self, names: &[String], k: usize, n: usize) -> Result<Ptr, String> {
        let mut all = vec![];
        for x in names {
            let t = self.g.tensor(x)?;
            if t.ty != gguf::F16 || t.dims != [k, n] { return Err(format!("{x}: expected {k} x {n} in f16, found {:?} in type {}", t.dims, t.ty)); }
            all.extend_from_slice(self.g.read(t, 0, t.count(), &mut Aligned::new())?);
        }
        Ok(self.up(&all))
    }
}

/// The files the voice is made of. `known` says from their names and headers whether all are there.
pub struct Files { pub llama: PathBuf, pub encoder: PathBuf, pub flow: PathBuf, pub extra: PathBuf, pub prompt: PathBuf, pub wave: PathBuf }
impl Files {
    /// Beside the model, in the folders the authors' download has.
    pub fn near(dir: &Path) -> Result<Files, String> {
        let is = |p: &Path, what: &str| Gguf::open(p).is_ok_and(|g| matches!(g.meta.get("general.architecture"), Some(gguf::Value::Str(s)) if s == what.as_bytes()));
        let find = |sub: &str, what: &str, also: &str| [dir.join(sub), dir.to_path_buf()].iter().filter_map(|d| std::fs::read_dir(d).ok()).flat_map(|d| d.flatten().map(|e| e.path()))
            .find(|p| p.extension().is_some_and(|x| x == "gguf") && (also.is_empty() || p.file_name().is_some_and(|n| n.to_string_lossy().contains(also))) && is(p, what))
            .ok_or_else(|| format!("no voice: a file with '{what}' is missing in {} (folder {sub})", dir.display()));
        Ok(Files { llama: find("tts", "llama", "tts")?, encoder: find("token2wav-gguf", "upsample_encoder_v2", "")?, flow: find("token2wav-gguf", "flow_matching", "")?, extra: find("token2wav-gguf", "flow_extra", "")?,
            prompt: find("token2wav-gguf", "t2w_prompt_cache", "")?, wave: find("token2wav-gguf", "causal_hift", "")? })
    }
}

/// Random numbers of its own: the same seed gives the same voice.
pub struct Dice(u64);
impl Dice {
    pub fn new(seed: u64) -> Dice { Dice(seed ^ 0x9E37_79B9_7F4A_7C15) }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    /// From 0 to below 1.
    pub fn even(&mut self) -> f32 { (self.next() >> 40) as f32 / 16777216.0 }
    pub fn normal(&mut self) -> f32 {
        let (a, b) = (1.0 - (self.next() >> 11) as f64 / (1u64 << 53) as f64, (self.next() >> 11) as f64 / (1u64 << 53) as f64);
        ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }
}

/// From sound tokens to sound.
pub struct Voice { pub(crate) card: Card, pub speaker: speak::Speaker, pub flow: flow::Flow, pub wave: wave::Wave, pub vram: [usize; 3] }
impl Voice {
    pub fn load(files: &Files, s: Stream) -> Result<Voice, String> {
        let k = Kernels::new()?;
        let mut v = [Vram::new(), Vram::new(), Vram::new()];
        let ones = v[0].get(4096 * 4);
        s.copy_h2d(ones, vec![1f32; 4096].as_ptr() as _, 4096 * 4);
        s.sync();
        let card = Card { s, k, ones };
        let speaker = speak::Speaker::load(&files.llama, card, &mut v[0])?;
        let flow = flow::Flow::load(files, card, &mut v[1])?;
        let wave = wave::Wave::load(&files.wave, card, &mut v[2])?;
        Ok(Voice { card, speaker, flow, wave, vram: v.map(|v| v.total) })
    }
    /// From now on it calculates on this stream.
    /// Of the `t` frames at `flow.mel` the first `n` become as quiet as the quietest in each band.
    pub fn quiet(&mut self, t: usize, n: usize) {
        let (s, at) = (self.card.s, self.flow.mel);
        let mut v = vec![0f32; t * flow::MELS];
        s.sync();
        s.copy_d2h(v.as_mut_ptr() as _, at, v.len() * 4);
        s.sync();
        let low: Vec<f32> = (0..flow::MELS).map(|b| v.iter().skip(b).step_by(flow::MELS).copied().fold(f32::MAX, f32::min)).collect();
        let v: Vec<f32> = low.repeat(n.min(t));
        s.copy_h2d(at, v.as_ptr() as _, v.len() * 4);
        s.sync();
    }
    pub fn move_to(&mut self, s: Stream) { self.card.s.sync(); self.card.s = s; self.speaker.card.s = s; self.flow.card.s = s; self.wave.card.s = s; }
}

/// The head of a WAV file with `n` bytes of samples, 16 bits each.
pub fn wav_head(n: usize) -> Vec<u8> {
    let n = n as u32;
    let mut o = b"RIFF".to_vec();
    o.extend((36 + n).to_le_bytes());
    o.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    o.extend((RATE as u32).to_le_bytes());
    o.extend((RATE as u32 * 2).to_le_bytes());
    o.extend(b"\x02\0\x10\0data");
    o.extend(n.to_le_bytes());
    o
}
/// The same for two channels.
pub fn wav2(pcm: &[[f32; 2]]) -> Vec<u8> {
    let mut o = wav_head(pcm.len() * 4);
    (o[22], o[32]) = (2, 4);
    o[28..32].copy_from_slice(&(RATE as u32 * 4).to_le_bytes());
    o.extend(pcm.iter().flat_map(|x| pcm16(x)));
    o
}
pub fn wav(pcm: &[f32]) -> Vec<u8> { [wav_head(pcm.len() * 2), pcm16(pcm)].concat() }
pub fn pcm16(pcm: &[f32]) -> Vec<u8> { pcm.iter().flat_map(|x| ((x * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()).collect() }

#[test] fn a_wav_file() {
    let w = wav(&[0.0, 1.0, -1.0, 2.0]);
    assert_eq!(w.len(), 52);
    assert_eq!((&w[..4], &w[4..8], &w[8..16]), (&b"RIFF"[..], &44u32.to_le_bytes()[..], &b"WAVEfmt "[..]));
    assert_eq!((&w[24..28], &w[40..44]), (&24000u32.to_le_bytes()[..], &8u32.to_le_bytes()[..]));
    assert_eq!(w[44..], [0, 0, 0xff, 0x7f, 1, 0x80, 0xff, 0x7f], "what is too loud is cut off");
}
#[test] fn dice_are_fair() {
    let mut d = Dice::new(1);
    let v: Vec<f64> = (0..100000).map(|_| d.normal() as f64).collect();
    let (m, s) = (v.iter().sum::<f64>() / 1e5, v.iter().map(|x| x * x).sum::<f64>() / 1e5);
    assert!(m.abs() < 0.02 && (s - 1.0).abs() < 0.02, "mean {m}, variance {s}");
    let v: Vec<f32> = (0..100000).map(|_| d.even()).collect();
    assert!(v.iter().all(|x| (0.0..1.0).contains(x)) && (v.iter().sum::<f32>() / 1e5 - 0.5).abs() < 0.01);
}
