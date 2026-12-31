// Sound on its way to MiniCPM-o's ears: a recording is opened (WAV here, others by the system, see decode.rs), brought to 16,000 samples a second and one channel, and turned into 100 frames a second of
// 80 numbers each, the logarithms of how loud it is around 80 pitches (Whisper's mel spectrogram). After the authors' processing_minicpmo.py: a recording
// is cut every 30 seconds and each piece is judged by its own loudest moment; a live one is judged by the last 20 to 30 seconds.
use crate::picture::each_chunk;
use std::f64::consts::PI;
use std::sync::OnceLock;

pub const RATE: usize = 16000;
/// Numbers of a frame.
pub const MELS: usize = 80;
const N: usize = 400; // samples a frame looks at
const HOP: usize = 160; // samples from one frame to the next
const BINS: usize = N / 2 + 1;
/// Frames of a piece, and its samples.
pub const PIECE: usize = 3000;
const PIECE_SAMPLES: usize = PIECE * HOP;
pub const LONGEST_S: usize = 3600; // seconds
type Frame = [f32; MELS];

// ---------------------------------------------------------------- files
/// The sound in a file, as the model wants it.
pub fn open(data: &[u8]) -> Result<Vec<f32>, String> {
    let (pcm, rate) = if data.starts_with(b"RIFF") { wav(data)? } else { super::decode::open(data)? };
    if pcm.len() / rate >= LONGEST_S { return Err("a recording may be an hour long at most".into()); }
    Ok(resample(&pcm, rate))
}
/// The samples of a WAV file, its channels made one, and how many there are in a second.
pub fn wav(d: &[u8]) -> Result<(Vec<f32>, usize), String> {
    let le = |at: usize, n: usize| d.get(at..at + n).map(|b| b.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64) as usize);
    let bad = || "the WAV file is damaged".to_string();
    if d.get(..4) != Some(b"RIFF") || d.get(8..12) != Some(b"WAVE") { return Err(bad()); }
    let (mut at, mut form) = (12, None);
    loop {
        let (name, n) = (d.get(at..at + 4).ok_or("the WAV file has no sound in it")?, le(at + 4, 4).ok_or_else(bad)?);
        at += 8;
        if name == b"fmt " {
            let of = |i: usize, k: usize| le(at + i, k).ok_or_else(bad);
            let kind = if of(0, 2)? == 0xFFFE { of(24, 2)? } else { of(0, 2)? };
            form = Some((kind, of(2, 2)?, of(4, 4)?, of(14, 2)?));
        } else if name == b"data" {
            let (kind, channels, rate, bits) = form.ok_or_else(bad)?;
            if !(1..=64).contains(&channels) || !(1000..=768_000).contains(&rate) { return Err(bad()); }
            let data = &d[at.min(d.len())..at.saturating_add(n).min(d.len())]; // whoever writes a file while it is recorded cannot know its length
            return Ok((mono(data, kind, bits, channels)?, rate));
        }
        at = at.saturating_add(n).saturating_add(n & 1);
    }
}
/// One channel out of all. `kind`: 1 for whole numbers, 3 for floats, as in WAV files.
pub fn mono(data: &[u8], kind: usize, bits: usize, channels: usize) -> Result<Vec<f32>, String> {
    let one: fn(&[u8]) -> f32 = match (kind, bits) {
        _ if channels == 0 => return Err("a recording without a channel".into()),
        (1, 8) => |b| (b[0] as f32 - 128.0) / 128.0,
        (1, 16) => |b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
        (1, 24) => |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8388608.0,
        (1, 32) => |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0,
        (3, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        (3, 64) => |b| f64::from_le_bytes(b.try_into().unwrap()) as f32,
        _ => return Err(format!("samples of this kind (format {kind}, {bits} bits) are not supported: please send PCM")),
    };
    let wide = bits / 8;
    let v: Vec<f32> = data.chunks_exact(wide * channels).map(|x| x.chunks_exact(wide).map(one).sum::<f32>() / channels as f32).collect();
    if v.iter().any(|x| !x.is_finite()) { return Err("the recording is damaged".into()); }
    Ok(v)
}
/// To 16,000 samples a second, through a filter of 64 zero crossings under a Kaiser window: what 16,000 cannot hold is taken out, nothing folds back.
pub fn resample(x: &[f32], rate: usize) -> Vec<f32> {
    if rate == RATE || x.is_empty() { return x.to_vec(); }
    let gcd = { let (mut a, mut b) = (rate, RATE); while b > 0 { (a, b) = (b, a % b); } a };
    let (down, up) = (rate / gcd, RATE / gcd); // out[i] lies at i * down / up of the samples there are
    let edge = 0.95 * (RATE as f64 / rate as f64).min(1.0); // of the pitches they can hold
    let half = (32.0 / edge).ceil() as i64;
    let bessel = |x: f64| { let (mut s, mut t, mut k) = (1.0, 1.0, 1.0); while t > s * 1e-17 { t *= (x / (2.0 * k)).powi(2); s += t; k += 1.0; } s };
    let table: Vec<Vec<f32>> = (0..up).map(|p| {
        let w: Vec<f64> = (1 - half..=half).map(|j| {
            let t = j as f64 - p as f64 / up as f64;
            let r = t / half as f64;
            if r.abs() >= 1.0 { return 0.0; }
            let s = if t == 0.0 { 1.0 } else { (PI * edge * t).sin() / (PI * edge * t) };
            edge * s * bessel(10.0 * (1.0 - r * r).sqrt()) / bessel(10.0)
        }).collect();
        let sum: f64 = w.iter().sum();
        w.iter().map(|v| (v / sum) as f32).collect()
    }).collect();
    let mut out = vec![0f32; (x.len() as u64 * up as u64).div_ceil(down as u64) as usize];
    each_chunk(&mut out, 4096, |c, part| for (i, o) in part.iter_mut().enumerate() {
        let at = (c * 4096 + i) as u64 * down as u64;
        let (first, w) = ((at / up as u64) as i64 + 1 - half, &table[(at % up as u64) as usize]);
        *o = w.iter().enumerate().map(|(j, w)| usize::try_from(first + j as i64).ok().and_then(|k| x.get(k)).map_or(0.0, |v| v * w)).sum();
    });
    out
}

// ---------------------------------------------------------------- frames
struct Tables { hann: [f64; N], turn: [(f64, f64); N], /// for each pitch the first bin it hears, and how well it hears it and those behind
    ears: Vec<(usize, Vec<f64>)> }
fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        // Slaney's scale: even up to 1,000 Hz, then by equal factors
        let mel = |hz: f64| if hz < 1000.0 { hz * 0.015 } else { 15.0 + (hz / 1000.0).ln() * 27.0 / 6.4f64.ln() };
        let hz = |m: f64| if m < 15.0 { m / 0.015 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() };
        let at: Vec<f64> = (0..MELS + 2).map(|i| hz(mel(8000.0) * i as f64 / (MELS + 1) as f64)).collect();
        let ears = (0..MELS).map(|m| {
            let (a, b, c) = (at[m], at[m + 1], at[m + 2]);
            let w: Vec<f64> = (0..BINS).map(|k| { let f = k as f64 * RATE as f64 / N as f64; ((f - a) / (b - a)).min((c - f) / (c - b)).max(0.0) * 2.0 / (c - a) }).collect();
            let from = w.iter().position(|&x| x > 0.0).unwrap_or(0);
            (from, w[from..].iter().copied().take_while(|&x| x > 0.0).collect())
        }).collect();
        let angle = |i: usize| 2.0 * PI * i as f64 / N as f64;
        Tables { hann: std::array::from_fn(|i| 0.5 - 0.5 * angle(i).cos()), turn: std::array::from_fn(|i| (angle(i).cos(), -angle(i).sin())), ears }
    })
}
/// The Fourier transform of `n` numbers `step` apart; `n` divides N.
fn fourier(x: &[f64], step: usize, n: usize, out: &mut [(f64, f64)], turn: &[(f64, f64); N]) {
    if n == 1 { out[0] = (x[0], 0.0); return; }
    let r = [4, 5, 2].into_iter().find(|r| n.is_multiple_of(*r)).unwrap();
    let m = n / r;
    for k in 0..r { fourier(&x[k * step..], step * r, m, &mut out[k * m..][..m], turn); }
    let by = |a: (f64, f64), i: usize| { let w = turn[i * step % N]; (a.0 * w.0 - a.1 * w.1, a.0 * w.1 + a.1 * w.0) };
    for q in 0..m {
        let mut t = [(0.0, 0.0); 5];
        for k in 0..r { t[k] = by(out[k * m + q], k * q); }
        for j in 0..r {
            let mut s = t[0];
            for k in 1..r { let v = by(t[k], k * j * m); s = (s.0 + v.0, s.1 + v.1); }
            out[q + j * m] = s;
        }
    }
}
/// The logarithms of frame `i` of these samples; before the first and behind the last they are seen as in a mirror.
fn frame(pcm: &[f32], i: usize) -> Frame {
    let (t, last) = (tables(), pcm.len() as i64 - 1);
    let mut x = [0f64; N];
    for (j, x) in x.iter_mut().enumerate() {
        let k = (i * HOP + j) as i64 - (N / 2) as i64;
        *x = pcm[(if k < 0 { -k } else if k > last { 2 * last - k } else { k }) as usize] as f64 * t.hann[j];
    }
    let mut f = [(0.0, 0.0); N];
    fourier(&x, 1, N, &mut f, &t.turn);
    std::array::from_fn(|m| { let (from, w) = &t.ears[m]; let s: f64 = w.iter().zip(&f[*from..]).map(|(w, f)| w * (f.0 * f.0 + f.1 * f.1)).sum(); s.max(1e-10).log10() as f32 })
}
fn top(v: &[Frame]) -> f32 { v.iter().flatten().fold(f32::MIN, |a, &b| a.max(b)) }
/// What is 80 dB below the loudest moment or less counts the same.
fn even(v: &Frame, top: f32) -> Frame { v.map(|x| (x.max(top - 8.0) + 4.0) / 4.0) }

/// The frames of a recording, one after another; every `PIECE` of them belong together.
pub fn frames(pcm: &[f32]) -> Vec<f32> {
    let mut out = vec![];
    for piece in pcm.chunks(PIECE_SAMPLES) {
        let mut full = piece.to_vec();
        full.resize(PIECE_SAMPLES, 0.0); // as long as every other, so that nothing is seen in a mirror behind its end
        let mut v = vec![[0f32; MELS]; PIECE];
        each_chunk(&mut v, 64, |c, part| for (i, o) in part.iter_mut().enumerate() { *o = frame(&full, c * 64 + i); });
        let loud = top(&v);
        out.extend(v[..piece.len().div_ceil(HOP)].iter().flat_map(|x| even(x, loud)));
    }
    out
}
/// Tokens that a piece of `n` frames becomes.
pub fn tokens(n: usize) -> usize { n.div_ceil(2) / 5 }
/// Frames of every piece of a recording that has `n`.
pub fn pieces(n: usize) -> impl Iterator<Item = usize> { (0..n).step_by(PIECE).map(move |o| PIECE.min(n - o)) }

/// A live recording, second by second. Its first part is a little longer, because a frame also looks at what comes after it.
#[derive(Default)]
pub struct Live { pcm: Vec<f32>, /// frames of `pcm` that no longer change, as far as they are known
    known: Vec<Frame>, /// frame of the recording at which `pcm` begins, and the first one the ears have not heard
    base: usize, next: usize }
impl Live {
    pub const FIRST: usize = 16480;
    /// Samples that the next part has to have.
    pub fn wants(&self) -> usize { if self.next == 0 { Self::FIRST } else { RATE } }
    /// The frames for one more second, and two more on either side (none before the first).
    pub fn hear(&mut self, part: &[f32]) -> Vec<f32> {
        assert_eq!(part.len(), self.wants());
        self.pcm.extend_from_slice(part);
        if self.pcm.len() >= 30 * RATE { // ten seconds are forgotten
            self.pcm.drain(..10 * RATE);
            self.known.drain(..10 * RATE / HOP);
            self.base += 10 * RATE / HOP;
        }
        let all = self.pcm.len() / HOP;
        let sure = (self.pcm.len() - N / 2) / HOP + 1; // these do not look behind the end
        for i in self.known.len()..sure { self.known.push(frame(&self.pcm, i)); }
        // the first two of what is left and the last ones look into the mirror; they only count for the loudest moment
        let loud = if self.pcm.len() < 5 * RATE { -2.0 } else { top(&self.known[2..]).max(top(&[frame(&self.pcm, 0), frame(&self.pcm, 1)])).max((sure..all).map(|i| top(&[frame(&self.pcm, i)])).fold(f32::MIN, f32::max)) };
        let (from, to) = (self.next.saturating_sub(2) - self.base, self.next + 102 - self.base);
        self.next += 100;
        self.known[from..to].iter().flat_map(|x| even(x, loud)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sine(hz: f64, rate: usize, n: usize) -> Vec<f32> { (0..n).map(|i| (0.5 * (2.0 * PI * hz * i as f64 / rate as f64).sin()) as f32).collect() }
    fn file(kind: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut v = b"RIFF\0\0\0\0WAVELIST\x03\0\0\0abc\0fmt \x10\0\0\0".to_vec();
        for x in [kind, channels] { v.extend(x.to_le_bytes()); }
        v.extend(rate.to_le_bytes());
        v.extend([0; 6]);
        v.extend(bits.to_le_bytes());
        v.extend(b"data");
        v.extend((data.len() as u32).to_le_bytes());
        v.extend(data);
        v
    }
    #[test]
    fn wav_files() {
        let near = |d: Vec<u8>, want: &[f32]| { let (v, rate) = wav(&d).unwrap(); assert_eq!(rate, 8000); assert_eq!(v.len(), want.len()); for (a, b) in v.iter().zip(want) { assert!((a - b).abs() < 1e-6, "{v:?}"); } };
        near(file(1, 1, 8000, 16, &[0, 0x40, 0, 0x80]), &[0.5, -1.0]);
        near(file(1, 2, 8000, 16, &[0, 0x40, 0, 0]), &[0.25]);
        near(file(1, 1, 8000, 8, &[128, 192]), &[0.0, 0.5]);
        near(file(1, 1, 8000, 24, &[0, 0, 0xC0]), &[-0.5]);
        near(file(3, 1, 8000, 32, &0.75f32.to_le_bytes()), &[0.75]);
        let mut cut = file(1, 1, 8000, 16, &[0, 0x40, 0, 0x80]);
        cut.truncate(cut.len() - 1);
        near(cut, &[0.5]);
        for bad in [&b""[..], b"RIFF", b"RIFF\0\0\0\0WAVE", b"RIFF\0\0\0\0WAVEfmt \xff\xff\xff\xff", b"ID3\x04 something else"] { assert!(open(bad).is_err()); }
        assert!(open(&file(7, 1, 8000, 8, &[0; 100])).is_err());
        assert!(open(&file(1, 0, 8000, 16, &[0; 100])).is_err());
        assert!(open(&file(3, 1, 8000, 32, &f32::NAN.to_le_bytes())).is_err());
    }
    #[test]
    fn other_rates() {
        for rate in [8000, 22050, 24000, 44100, 48000] {
            let v = resample(&sine(1000.0, rate, rate), rate);
            assert_eq!(v.len(), RATE);
            for (i, (a, b)) in v.iter().zip(sine(1000.0, RATE, RATE)).enumerate().skip(500).take(15000) { assert!((a - b).abs() < 2e-4, "{rate}: sample {i}: {a}, {b}"); }
        }
        assert!(resample(&sine(9000.0, 48000, 48000), 48000)[500..15500].iter().all(|x| x.abs() < 1e-3)); // too high for 16,000: gone, not another tone
    }
    #[test]
    fn frames_by_the_formula() {
        let pcm: Vec<f32> = sine(440.0, RATE, 4000).iter().zip(sine(3000.0, RATE, 4000)).map(|(a, b)| a + b * 0.1).collect();
        let t = tables();
        for i in [0, 1, 7, 24] {
            let x: Vec<f64> = (0..N).map(|j| { let k = (i * HOP + j) as i64 - 200; pcm[if k < 0 { -k } else if k > 3999 { 7998 - k } else { k } as usize] as f64 * t.hann[j] }).collect();
            let power: Vec<f64> = (0..BINS).map(|k| { let s = (0..N).fold((0.0, 0.0), |s, j| { let a = 2.0 * PI * (k * j) as f64 / N as f64; (s.0 + x[j] * a.cos(), s.1 + x[j] * a.sin()) }); s.0 * s.0 + s.1 * s.1 }).collect();
            for (m, got) in frame(&pcm, i).iter().enumerate() {
                let (from, w) = &t.ears[m];
                let want = w.iter().zip(&power[*from..]).map(|(a, b)| a * b).sum::<f64>().max(1e-10).log10() as f32;
                assert!((got - want).abs() < 1e-5, "frame {i}, pitch {m}: {got}, {want}");
            }
        }
    }
    /// A recording heard live has the frames of the whole one, as long as the loudest moment is the same.
    #[test]
    fn live_as_a_whole() {
        let mut pcm = sine(500.0, RATE, 45 * RATE + 480);
        for (i, x) in pcm.iter_mut().enumerate() { *x *= 0.6 + 0.4 * (i as f32 / 3000.0).sin(); }
        let mut live = Live::default();
        let (mut at, mut n) = (0, 0);
        while at + live.wants() <= pcm.len() {
            let w = live.wants();
            let v = live.hear(&pcm[at..at + w]);
            at += w;
            assert_eq!(v.len(), if n == 0 { 102 } else { 104 } * MELS);
            if n >= 5 {
                let from = n * 100 - 2;
                for i in 0..104 { let want = frame(&pcm, from + i); for (m, x) in want.iter().enumerate() { let got = v[i * MELS + m] * 4.0 - 4.0; assert!(got >= x - 1e-3 && (got - x < 1e-3 || got < 0.0), "second {n}, frame {i}: {got}, {x}"); } }
            }
            n += 1;
        }
        assert_eq!(n, 45);
        assert_eq!((tokens(3000), tokens(100), tokens(9), tokens(1)), (300, 10, 1, 0));
        assert_eq!(pieces(6100).collect::<Vec<_>>(), [3000, 3000, 100]);
    }
}
