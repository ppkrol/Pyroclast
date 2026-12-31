// An answer that is spoken while it is being written. The words come one by one; every ten of them the small Llama says them, and every 25 sound tokens
// become a second of sound. The language model waits meanwhile: all of it runs on the engine's own stream, between two of its passes.
use super::speak::WORDS;
use super::*;

/// The engine keeps what the language model thought at the last so many tokens, by their positions. It may already be a few tokens ahead, and words wait
/// here until there are ten and one more.
pub const HEARD: usize = 64;
const THOUGHT: usize = 2048;
/// How a live answer begins, as at the authors': with so many tokens of silence, of whose frames the first ones are made still; its first window may have
/// as few as FIRST tokens, and an answer that ends before it has said anything is filled up to SHORT. SEAM: samples on either side of where the silence ends.
const SILENCE: u16 = 4218;
const BEFORE: usize = 3;
const STILL: usize = 2;
const FIRST: usize = 10;
const SHORT: usize = 8;
const SEAM: f64 = 720.0;

/// How long the parts of an answer took, in milliseconds, and how much sound came of it.
#[derive(Default, Clone, Copy, Debug)]
pub struct Told { /// of a live answer
    pub seconds: usize, pub samples: usize, pub sounds: usize, pub speaking: f64, pub sounding: f64 }

pub struct Talker { pub v: Voice, ring: Ptr, words: Vec<(u32, usize)>, sounds: Vec<u16>, on: bool, /// of a live answer: whether something of it was heard, frames that are still to be made still, and samples made
    heard: bool, still: usize, made: usize, pub told: Told, /// for tests: the words and what was thought at them
    pub kept: Option<(Vec<u32>, Vec<f32>)> }
impl Talker {
    pub fn new(mut v: Voice, s: Stream) -> Talker { v.move_to(s); let ring = hip::malloc(HEARD * THOUGHT * 4); Talker { v, ring, words: vec![], sounds: vec![], on: false, heard: false, still: 0, made: 0, told: Told::default(), kept: None } }
    /// Where the engine is to leave its thoughts: see `Engine::overhear`.
    pub fn ring(&self) -> Ptr { self.ring }
    /// A new answer.
    pub fn begin(&mut self, seed: u64) {
        self.v.speaker.begin(seed);
        self.v.flow.begin();
        self.v.wave.begin();
        self.words.clear();
        self.sounds.clear();
        (self.on, self.told) = (true, Told::default());
    }
    /// A word of the answer, which stands at `pos` in the chat. The language model must have gone on from every word but this one. `out` gets the sound and
    /// says whether to go on.
    pub fn word(&mut self, id: u32, pos: usize, out: &mut dyn FnMut(&[f32]) -> bool) -> Result<(), String> {
        if !self.on { return Ok(()); }
        self.words.push((id, pos));
        if self.words.len() > WORDS { self.say(WORDS, false, out)?; }
        Ok(())
    }
    /// The answer is over. `heard`: whether the language model has gone on from its last word, too; if not, that one is not said.
    pub fn end(&mut self, heard: bool, out: &mut dyn FnMut(&[f32]) -> bool) -> Result<(), String> {
        if !heard { self.words.pop(); }
        // without a single word there is nothing to say
        if self.on && !(self.words.is_empty() && self.told.sounds == 0) { self.say(self.words.len(), true, out)?; }
        if self.on && !self.sounds.is_empty() {
            let t = std::time::Instant::now();
            let n = self.v.flow.window(&self.sounds, true, None)?;
            let p = self.v.wave.go_on(self.v.flow.mel, n, true, None);
            self.told.sounding += t.elapsed().as_secs_f64() * 1000.0;
            self.told.samples += p.len();
            out(&p);
        }
        self.on = false;
        Ok(())
    }
    /// Forgets the answer that was being given, or the one before: the next second begins a new one.
    pub fn hush(&mut self) { (self.on, self.told) = (false, Told::default()); self.words.clear(); self.sounds.clear(); }
    /// The words of one more second of a live answer, and where they stand in the chat; `over`: it ends with them. Returns its sound: a whole second, or nothing if
    /// the answer has hardly begun, or what is left at the end. The first second has silence in front, because what comes after it is just as long as it takes.
    pub fn second(&mut self, words: &[(u32, usize)], over: bool, seed: u64) -> Result<Vec<f32>, String> {
        if !self.on {
            self.begin(seed);
            // three tokens of silence, so that the second second always has something to say
            self.sounds = vec![SILENCE; BEFORE];
            (self.heard, self.still, self.made) = (false, STILL, 0);
        }
        let t = std::time::Instant::now();
        let (ids, thoughts): (Vec<u32>, Vec<Ptr>) = words.iter().map(|&(id, pos)| (id, f(self.ring, pos % HEARD * THOUGHT))).unzip();
        let began = self.told.seconds == 0;
        let new = self.v.speaker.second(&ids, &thoughts, over, !over && !began)?;
        self.told.seconds += 1;
        self.told.sounds += new.len();
        self.sounds.extend(&new);
        self.told.speaking += t.elapsed().as_secs_f64() * 1000.0;
        let t = std::time::Instant::now();
        let mut pcm = vec![];
        let first = !self.heard && !over;
        while self.sounds.len() >= if first { FIRST } else { WINDOW } {
            let n = self.sounds.len().min(WINDOW);
            self.window(n, false, &mut pcm)?;
            self.sounds.drain(..n - AHEAD);
        }
        if over {
            if !self.heard && self.sounds.len() < SHORT { self.sounds.resize(SHORT, SILENCE); }
            self.window(self.sounds.len(), true, &mut pcm)?;
            self.sounds.clear();
            self.on = false;
        } else if !pcm.is_empty() && pcm.len() < RATE { let mut whole = vec![0.0; RATE - pcm.len()]; whole.append(&mut pcm); pcm = whole; }
        self.told.sounding += t.elapsed().as_secs_f64() * 1000.0;
        self.told.samples += pcm.len();
        Ok(pcm)
    }
    /// The first `n` sounds that wait. The very first frames are made still, and where the silence before an answer meets its first sound the voice clicks:
    /// it is turned down there for a moment. Both as the authors do it.
    fn window(&mut self, n: usize, last: bool, pcm: &mut Vec<f32>) -> Result<(), String> {
        let t = self.v.flow.window(&self.sounds[..n], last, None)?;
        let still = self.still.min(t);
        if still > 0 { self.v.quiet(t, still); self.still -= still; }
        let mut p = self.v.wave.go_on(self.v.flow.mel, t, last, None);
        let centre = (2 * BEFORE * HOP) as f64;
        for (i, x) in p.iter_mut().enumerate() {
            let d = ((self.made + i) as f64 - centre).abs() / SEAM;
            if d < 1.0 { *x = (*x as f64 * (0.5 - 0.5 * (std::f64::consts::PI * d).cos())) as f32; }
        }
        self.made += p.len();
        self.heard |= !p.is_empty();
        pcm.append(&mut p);
        Ok(())
    }
    fn say(&mut self, n: usize, last: bool, out: &mut dyn FnMut(&[f32]) -> bool) -> Result<(), String> {
        let (ids, thoughts): (Vec<u32>, Vec<Ptr>) = self.words.drain(..n).map(|(id, pos)| (id, f(self.ring, pos % HEARD * THOUGHT))).unzip();
        if let Some((w, h)) = &mut self.kept {
            let s = self.v.card.s;
            s.sync();
            for (id, t) in ids.iter().zip(&thoughts) { let n = h.len(); w.push(*id); h.resize(n + THOUGHT, 0.0); s.copy_d2h(h[n..].as_mut_ptr() as _, *t, THOUGHT * 4); s.sync(); }
        }
        let (t, mut sounding, mut fault) = (std::time::Instant::now(), 0.0, None);
        let (Voice { speaker, flow, wave, .. }, sounds, told) = (&mut self.v, &mut self.sounds, &mut self.told);
        let went = speaker.text(&ids, &thoughts, last, &mut |s| {
            sounds.push(s);
            told.sounds += 1;
            if sounds.len() < WINDOW { return true; }
            let t = std::time::Instant::now();
            let n = match flow.window(sounds, false, None) { Ok(n) => n, Err(e) => { fault = Some(e); return false; } };
            let p = wave.go_on(flow.mel, n, false, None);
            sounds.drain(..WINDOW - AHEAD);
            sounding += t.elapsed().as_secs_f64() * 1000.0;
            told.samples += p.len();
            out(&p)
        })?;
        told.sounding += sounding;
        told.speaking += t.elapsed().as_secs_f64() * 1000.0 - sounding;
        if let Some(e) = fault { self.on = false; return Err(e); }
        self.on &= went;
        Ok(())
    }
}
