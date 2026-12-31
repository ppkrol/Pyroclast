// An answer that is spoken while it is being written. The words come one by one; every ten of them the small Llama says them, and every 25 sound tokens
// become a second of sound. The language model waits meanwhile: all of it runs on the engine's own stream, between two of its passes.
use super::speak::WORDS;
use super::*;

/// The engine keeps what the language model thought at the last so many tokens, by their positions. It may already be a few tokens ahead, and words wait
/// here until there are ten and one more.
pub const HEARD: usize = 64;
const THOUGHT: usize = 2048;

/// How long the parts of an answer took, in milliseconds, and how much sound came of it.
#[derive(Default, Clone, Copy, Debug)]
pub struct Told { pub samples: usize, pub sounds: usize, pub speaking: f64, pub sounding: f64 }

pub struct Talker { pub v: Voice, ring: Ptr, words: Vec<(u32, usize)>, sounds: Vec<u16>, on: bool, pub told: Told, /// for tests: the words and what was thought at them
    pub kept: Option<(Vec<u32>, Vec<f32>)> }
impl Talker {
    pub fn new(mut v: Voice, s: Stream) -> Talker { v.move_to(s); let ring = hip::malloc(HEARD * THOUGHT * 4); Talker { v, ring, words: vec![], sounds: vec![], on: false, told: Told::default(), kept: None } }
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
