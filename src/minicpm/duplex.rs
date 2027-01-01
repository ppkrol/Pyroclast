// A live conversation: MiniCPM-o listens and speaks at the same time. Time goes in seconds. Each brings
//   <unit> [<user_video_slot> a picture </user_video_slot>] <user_audio_slot> ten tokens of sound </user_audio_slot> <ai_spoken_slot>
// and there the model decides whether to listen (<|listen|>) or to speak (<|speak|>, then at most 18 words, then <|chunk_eos|>), and the second ends with
// </ai_spoken_slot></unit>. An answer goes on over as many seconds as it takes, until <|turn_eos|>; within it there is nothing to decide. What it says in a
// second becomes a second of sound (voice/talk.rs). With tools a second has a second slot behind the spoken one, for what it does without a word (tools.rs). All this is the authors' protocol (cap_duplex.py), and so are the numbers in `Manner`.
use super::tools::{self, Close, Deed, Silent};
use super::voice::{talk::Talker, Dice};
use crate::picture::Picture;
use crate::run::{Engine, Live};
use crate::tok::{mini::*, Tokenizer};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::Instant;

/// Samples a second of what is heard, and the silence before it: the ears need a little more than a second to begin with.
pub const HEARD: usize = 16000;
const BEFORE: usize = 560;
/// What the authors' code says to the model if nothing else is wanted.
pub const SYSTEM: &str = "Streaming Omni Conversation.";
/// Tokens a second can bring besides a picture.
const MOST: usize = 48;

#[derive(Clone, Debug)]
pub struct Manner { pub temp: f32, pub top_k: usize, pub top_p: f32, pub again: f32, pub window: usize, /// speaks if it is likelier than this, against listening
    pub bar: f32, /// steps of a second: the decision, the words and the end
    pub steps: usize, pub seed: u64 }
impl Default for Manner { fn default() -> Manner { Manner { temp: 0.7, top_k: 100, top_p: 0.8, again: 1.05, window: 512, bar: 0.3, steps: 20, seed: 0 } } }

/// What came of a second. `chance`: of speaking, against listening; `sound`: 24,000 samples a second.
#[derive(Default, Clone, Debug)]
pub struct Second { pub speaks: bool, pub chance: f32, pub text: String, pub words: Vec<u32>, pub over: bool, pub sound: Vec<f32>, pub sounds: usize, pub ms: Times, /// tokens in the chat now; those that were forgotten before it
    pub tokens: usize, pub forgot: usize, /// for comparisons: the likeliest tokens at every step, if asked for
    pub scores: Vec<Vec<(u32, f32)>> }
#[derive(Default, Clone, Copy, Debug)]
pub struct Times { pub hear: f64, pub see: f64, pub read: f64, pub write: f64, pub say: f64, pub all: f64 }

pub struct Dialogue {
    manner: Manner, dice: Dice, pcm: VecDeque<f32>,
    /// tokens that end the last second: nobody asks what follows them, so they are read with the next one
    rest: Vec<u32>, starts: VecDeque<usize>, said: Vec<u32>, open: bool, n: u64, answers: u64, broken: Vec<u8>,
    /// set from elsewhere: the user wants it to be quiet now
    pub stop: Arc<AtomicBool>,
    /// for comparisons: what it has to say in each second, whatever it would like to; and whether to keep scores
    pub follow: Option<VecDeque<Vec<u32>>>, pub keep: bool,
    /// with tools: what goes on without a word, and what that has to be, for comparisons
    pub silent: Option<Silent>, pub follow_silent: Option<VecDeque<Vec<u32>>>, spoke: bool,
}
/// What came of a second's silent slot. `steps`: the tokens it wrote.
#[derive(Clone, Debug)]
pub struct Quiet { pub close: Close, pub steps: Vec<u32>, pub ms: f64, pub scores: Vec<Vec<(u32, f32)>> }
/// The beginning of the chat. `sample`: a recording of the voice it is to have in mind.
pub fn prologue(tk: &Tokenizer, system: &str, sample: Option<&Picture>) -> (Vec<u32>, usize) {
    let mut ids = vec![crate::tok::qwen::START];
    // the end of the line goes with the text: together they may be fewer tokens
    ids.extend(tk.encode(&format!("system\n{system}{}", if sample.is_some() { "\n" } else { "" })));
    let mut at = 0;
    if let Some(s) = sample {
        ids.push(SOUND);
        at = ids.len();
        ids.extend(s.ids());
        ids.push(SOUND_END);
    }
    ids.push(crate::tok::qwen::END);
    (ids, at)
}
/// The beginning with tools. Here the authors' code reads every part by itself, and the texts before and behind the recording are the user's affair.
pub fn prologue_tools(tk: &Tokenizer, before: &str, sample: Option<&Picture>, behind: &str, t: &tools::Tools) -> (Vec<u32>, usize) {
    let mut ids = vec![crate::tok::qwen::START];
    ids.extend(tk.encode("system\n"));
    ids.extend(tk.encode(before));
    let mut at = 0;
    if let Some(s) = sample {
        ids.push(SOUND);
        at = ids.len();
        ids.extend(s.ids());
        ids.push(SOUND_END);
    }
    ids.extend(tk.encode(behind));
    ids.extend(t.ids(tk));
    ids.push(crate::tok::qwen::END);
    (ids, at)
}
impl Dialogue {
    pub fn new(manner: Manner) -> Dialogue {
        Dialogue { dice: Dice::new(manner.seed), manner, pcm: vec![0.0; BEFORE].into(), rest: vec![], starts: VecDeque::new(), said: vec![], open: false, n: 0, answers: 0, broken: vec![], stop: Arc::default(), follow: None, keep: false, silent: None, follow_silent: None, spoke: false }
    }
    /// Reads the beginning and holds what the conversation needs, for at least `positions` tokens of it. `frame`: a picture as large as any that will come. Returns the bytes of VRAM held.
    pub fn begin(&mut self, e: &mut dyn Engine, eyes: Option<&std::path::Path>, (mut ids, at): (Vec<u32>, usize), sample: Option<Arc<Picture>>, positions: usize, frame: Option<&Picture>) -> Result<usize, String> {
        if e.live().is_none() { return Err("a live conversation needs MiniCPM-o with --slots 1".into()); }
        ids.push(UNIT); // `prepare` leaves the last one out
        let pictures: Vec<_> = sample.into_iter().map(|s| (at, s)).collect();
        if !pictures.is_empty() { e.open_eyes(eyes, &pictures)?; }
        e.set_pictures(pictures);
        e.switch_to(&ids);
        e.prepare(&ids)?;
        e.set_pictures(vec![]);
        e.live().unwrap().live_begin(eyes, positions, frame)
    }
    /// More of what the user's microphone hears.
    pub fn hear(&mut self, pcm: &[f32]) { self.pcm.extend(pcm); }
    /// Seconds that wait.
    pub fn waiting(&self) -> usize { self.pcm.len() / HEARD }
    /// Whether an answer is being given.
    pub fn speaking(&self) -> bool { self.open }

    /// The next second, if enough was heard. None: not yet.
    pub fn second(&mut self, e: &mut dyn Engine, mut talker: Option<&mut Talker>, picture: Option<&Picture>, tk: &Tokenizer) -> Result<Option<Second>, String> {
        let t0 = Instant::now();
        let l = e.live().ok_or("no live conversation")?;
        let want = l.live_wants();
        if self.pcm.len() < want { return Ok(None); }
        let part: Vec<f32> = self.pcm.drain(..want).collect();
        let mut s = Second::default();
        let over = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
        let sound = l.live_hear(&part)?;
        s.ms.hear = over(t0);
        let t = Instant::now();
        if let Some(p) = picture { l.live_see(p)?; }
        s.ms.see = over(t);
        let t = Instant::now();
        // what there is to tell of tools, and room for the silent slot
        let quarter = self.longest(l);
        let (told, more) = self.silent.as_mut().map_or((vec![], 0), |q| { let v = q.events(tk, quarter); let n = v.len() + q.steps[0].max(q.steps[1]) + 16; (v, n) });
        s.forgot = self.make_room(l, MOST + picture.map_or(0, |p| p.tokens() + 2) + more)?;
        let mut ids = std::mem::take(&mut self.rest);
        self.starts.push_back(l.live_room().0 + ids.len());
        ids.push(UNIT);
        let (mut seen, mut marks): (Vec<(usize, &[f32])>, Vec<(usize, u32)>) = (vec![], vec![]);
        if let Some(p) = picture {
            ids.push(VIDEO_SLOT);
            let (at, v, h) = (ids.len(), p.seen().ok_or("the picture was not read")?, e_width(&sound));
            ids.extend(p.ids());
            for (first, had, n) in p.runs() { seen.push((at + first, &v[had * h..(had + n) * h])); }
            if let Some(c) = &p.canvas { marks.extend(c.cells.iter().enumerate().filter(|c| c.1.mark != 0).map(|(i, c)| (at + i, c.mark))); }
            ids.push(VIDEO_SLOT_END);
        }
        ids.push(AUDIO_SLOT);
        seen.push((ids.len(), &sound));
        ids.extend((0..TEN as u64).map(|i| super::canvas::heard((self.n * TEN as u64 + i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))));
        ids.push(AUDIO_SLOT_END);
        ids.extend(told);
        ids.push(SPOKEN_SLOT);
        self.n += 1;
        let going = self.open;
        l.live_awake(true);
        let r = self.speak(l, &ids, &seen, &marks, &mut s, t);
        l.live_awake(false);
        let words = r?;
        s.tokens = l.live_room().0;
        let t = Instant::now();
        if s.speaks && !self.stop.load(SeqCst) {
            if let Some(v) = &mut talker {
                let before = if going { v.told.sounds } else { 0 };
                s.sound = v.second(&words, s.over, self.manner.seed.wrapping_add(self.answers))?;
                s.sounds = v.told.sounds - before;
            }
            self.broken.extend(s.words.iter().filter(|w| !tk.is_special(**w)).flat_map(|w| tk.bytes(*w)));
            s.text = whole_letters(&mut self.broken, s.over);
        }
        // stopped meanwhile, or before: nothing of this second is heard any more
        if self.stop.swap(false, SeqCst) {
            // the chat has to say that the answer is over, as it does when the model lets itself be interrupted: else it would go on with it at once
            if (going || s.speaks) && !s.over {
                let end = self.rest.iter().position(|t| *t == SPOKEN_SLOT_END).unwrap_or(0);
                self.rest.splice(..end, if s.speaks { vec![TURN_END, CHUNK_END] } else { vec![TALK, TURN_END, CHUNK_END] });
            }
            self.open = false;
            (s.speaks, s.over) = (false, false);
            (s.words, s.sound, s.text) = Default::default();
            self.broken.clear();
            self.answers += 1;
            if let Some(v) = &mut talker { v.hush(); }
        }
        if s.over { self.answers += 1; }
        s.ms.say = over(t);
        s.ms.all = over(t0);
        Ok(Some(s))
    }
    /// Reads the second and lets the model decide and write. Returns the words with their positions.
    fn speak(&mut self, l: &mut dyn Live, ids: &[u32], seen: &[(usize, &[f32])], marks: &[(usize, u32)], s: &mut Second, t: Instant) -> Result<Vec<(u32, usize)>, String> {
        let told = self.follow.as_mut().map(|f| f.pop_front().unwrap_or_default());
        let mut v = l.live_read(ids, seen, marks, true)?.to_vec();
        s.ms.read = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        s.chance = chance(&v);
        if self.keep { s.scores.push(best(&v, 8)); }
        let mut words = vec![];
        s.speaks = match &told { Some(x) => x.first() == Some(&TALK), None => !self.stop.load(SeqCst) && (self.open || s.chance > self.manner.bar) };
        let mut end = LISTEN;
        let (going, silent) = (self.open, self.silent.is_some());
        if s.speaks {
            end = CHUNK_END;
            v.copy_from_slice(l.live_read(&[TALK], &[], &[], true)?);
            for j in 1..self.manner.steps - 1 {
                if self.stop.load(SeqCst) { break; }
                if self.keep { s.scores.push(best(&v, 8)); }
                let w = match &told { Some(x) => x.get(j).copied().unwrap_or(CHUNK_END), None => {
                    if silent { tools::spoken(&mut v, going, words.is_empty()); } else { never(&mut v); }
                    draw(&mut v, &self.manner, &self.said, &mut self.dice)
                } };
                if matches!(w, CHUNK_END | CHUNK_SPOKEN) { end = w; break; }
                if w < crate::tok::qwen::START - 1 { self.said.push(w); }
                words.push((w, l.live_room().0));
                v.copy_from_slice(l.live_read(&[w], &[], &[], true)?);
                s.over = w == TURN_END;
                if silent && (s.over || w == TTS_PAD) { break; }
            }
            self.open = !s.over;
        }
        self.spoke = s.speaks;
        self.rest = vec![end, SPOKEN_SLOT_END];
        if !silent { self.rest.push(UNIT_END); }
        s.words = words.iter().map(|w| w.0).collect();
        s.ms.write = t.elapsed().as_secs_f64() * 1000.0;
        Ok(words)
    }
    /// The longest result of a tool, in tokens: a quarter of the context, because that much is forgotten at a time, and no more than can be read within a second.
    pub fn longest(&self, l: &dyn Live) -> usize { (l.live_room().1 / 4).min(4096) }
    /// The silent slot of the second that `second` has just done: thoughts and tool calls. Without tools there is none. `until`: then it has to go on in the next
    /// second, even if there are steps left. `tell` hears what happens.
    pub fn quiet(&mut self, e: &mut dyn Engine, tk: &Tokenizer, until: Option<Instant>, tell: &mut dyn FnMut(Deed)) -> Result<Option<Quiet>, String> {
        let Some(mut q) = self.silent.take() else { return Ok(None) };
        let l = e.live().ok_or("no live conversation")?;
        l.live_awake(true);
        let r = self.quietly(&mut q, l, tk, until, tell);
        l.live_awake(false);
        self.silent = Some(q);
        r.map(Some)
    }
    fn quietly(&mut self, q: &mut Silent, l: &mut dyn Live, tk: &Tokenizer, until: Option<Instant>, tell: &mut dyn FnMut(Deed)) -> Result<Quiet, String> {
        let t = Instant::now();
        let told = self.follow_silent.as_mut().map(|f| f.pop_front().unwrap_or_default());
        let most = told.as_ref().map_or(q.steps[self.spoke as usize], |x| x.len()).max(1);
        let (mut steps, mut scores) = (vec![], vec![]);
        let mut ids = std::mem::take(&mut self.rest);
        ids.push(SILENT_SLOT);
        q.begin();
        let close = loop {
            let v = l.live_read(&ids, &[], &[], true)?;
            if self.keep { scores.push(best(v, 8)); }
            let w = told.as_ref().and_then(|x| x.get(steps.len()).copied()).unwrap_or_else(|| q.choose(v));
            steps.push(w);
            ids = vec![w];
            if let Some(c) = q.take(w, tk, tell)? { break c; }
            if steps.len() >= most || steps.len() >= tools::FEWEST && until.is_some_and(|u| Instant::now() >= u) { q.pause(tell); ids.push(SILENT_LATER); break Close::Later; }
        };
        ids.extend([SILENT_SLOT_END, UNIT_END]);
        self.rest = ids;
        Ok(Quiet { close, steps, ms: t.elapsed().as_secs_f64() * 1000.0, scores })
    }
    /// If the context is nearly full, the oldest seconds are forgotten, at least a quarter of it. Returns how many tokens.
    fn make_room(&mut self, l: &mut dyn Live, need: usize) -> Result<usize, String> {
        let (len, most) = l.live_room();
        if len + need <= most { return Ok(0); }
        let Some(n) = oldest(&self.starts, (most / 4).max(need)) else { return Err("the context is too small for a second of this conversation".into()) };
        let first = self.starts[0];
        l.live_forget(first, n);
        while self.starts.front().is_some_and(|x| *x < first + n) { self.starts.pop_front(); }
        for x in &mut self.starts { *x -= n; }
        if l.live_room().0 + need > most { return Err("the context is too small for a second of this conversation".into()); }
        Ok(n)
    }
}
const TEN: usize = 10;
fn e_width(sound: &[f32]) -> usize { sound.len() / TEN }
/// How many tokens to forget: whole seconds from the first one on, at least `want`, and a multiple of four, because the context can only be moved by those.
/// The last second stays. If no number of seconds fits, a few tokens of the last one that goes are left.
fn oldest(starts: &VecDeque<usize>, want: usize) -> Option<usize> {
    let sums = || starts.iter().skip(1).map(|x| x - starts[0]);
    sums().find(|n| *n >= want && n % 4 == 0).or_else(|| sums().find(|n| *n >= want + 3).map(|n| n / 4 * 4)).or_else(|| sums().last().map(|n| n / 4 * 4)).filter(|n| *n > 0)
}
/// The chance of speaking, against listening: nothing else is asked at this place.
fn chance(l: &[f32]) -> f32 { 1.0 / (1.0 + (l[LISTEN as usize] - l[TALK as usize]).exp()) }
fn best(l: &[f32], n: usize) -> Vec<(u32, f32)> {
    let mut o: Vec<u32> = (0..l.len() as u32).collect();
    o.select_nth_unstable_by(n, |a, b| l[*b as usize].total_cmp(&l[*a as usize]));
    o.truncate(n);
    o.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]));
    o.into_iter().map(|i| (i, l[i as usize])).collect()
}
/// What may not be drawn within a second: decisions, and what only the program writes.
const NEVER: [u32; 13] = [LISTEN, TALK, VIDEO_SLOT, VIDEO_SLOT_END, AUDIO_SLOT, AUDIO_SLOT_END, SPOKEN_SLOT, SPOKEN_SLOT_END, EVENT_SLOT, EVENT_SLOT_END, EVENT, EVENT_END, TTS_PAD];
fn never(l: &mut [f32]) { for t in NEVER { l[t as usize] = f32::NEG_INFINITY; } }
/// Draws the next word. Whether the second is over is asked first, by the model's own chances; then the words are cut and weighed as usual. Temperature 0: the likeliest.
fn draw(l: &mut [f32], m: &Manner, said: &[u32], dice: &mut Dice) -> u32 {
    let end = CHUNK_END as usize;
    let top = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if m.temp <= 0.0 { if l[end] == top { return CHUNK_END; } } else {
        // what is e^30 less likely than the best adds nothing that a draw could notice
        let all: f64 = l.iter().filter(|x| **x > top - 30.0).map(|x| ((x - top) as f64).exp()).sum();
        if (dice.even() as f64) < ((l[end] - top) as f64).exp() / all { return CHUNK_END; }
    }
    l[end] = f32::NEG_INFINITY;
    let recent: std::collections::HashSet<u32> = said[said.len().saturating_sub(m.window)..].iter().copied().collect();
    for t in recent { let x = &mut l[t as usize]; *x = if *x > 0.0 { *x / m.again } else { *x * m.again }; }
    let top = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if m.temp <= 0.0 { return l.iter().position(|x| *x == top).unwrap() as u32; }
    // the `top_k` likeliest, of all that are not hopeless
    let mut far = 16.0;
    let mut o: Vec<u32> = loop {
        let o: Vec<u32> = (0..l.len() as u32).filter(|i| l[*i as usize] > top - far).collect();
        if o.len() >= m.top_k || far > 200.0 { break o; }
        far *= 2.0;
    };
    let better = |a: &u32, b: &u32| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b));
    if o.len() > m.top_k { o.select_nth_unstable_by(m.top_k, better); o.truncate(m.top_k); }
    o.sort_unstable_by(better);
    let p: Vec<f64> = o.iter().map(|i| (((l[*i as usize] - top) / m.temp) as f64).exp()).collect();
    let all: f64 = p.iter().sum();
    let mut before = 0.0;
    let keep = p.iter().enumerate().take_while(|(i, x)| { let stays = *i == 0 || before / all <= m.top_p as f64; before += **x; stays }).count();
    let mut left = dice.even() as f64 * p[..keep].iter().sum::<f64>();
    for i in 0..keep { left -= p[i]; if left < 0.0 { return o[i]; } }
    o[keep - 1]
}
/// Takes the whole letters out of `b`; the bytes of a letter that is not complete yet stay, unless nothing follows.
fn whole_letters(b: &mut Vec<u8>, last: bool) -> String {
    let n = match std::str::from_utf8(b) { Err(e) if e.error_len().is_none() && !last => e.valid_up_to(), _ => b.len() };
    let v: Vec<u8> = b.drain(..n).collect();
    String::from_utf8_lossy(&v).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    const N: usize = 248168;
    fn flat() -> Vec<f32> { vec![-50.0; N] }
    #[test] fn it_speaks_if_that_is_likely_enough() {
        let mut l = flat();
        (l[LISTEN as usize], l[TALK as usize]) = (3.0, 3.0);
        assert_eq!(chance(&l), 0.5);
        l[TALK as usize] = 1.0;
        assert!((chance(&l) - 0.119203).abs() < 1e-6);
        l[5] = 100.0; // other tokens do not matter
        assert!((chance(&l) - 0.119203).abs() < 1e-6);
    }
    #[test] fn the_end_of_a_second_comes_before_all_cuts() {
        // it has a tenth of the chances: with top_k 1 it would never come, but it is asked first
        let m = Manner { top_k: 1, ..Manner::default() };
        let mut dice = Dice::new(1);
        let n = (0..400).filter(|_| { let mut l = flat(); (l[7], l[CHUNK_END as usize]) = (0.9f32.ln(), 0.1f32.ln()); draw(&mut l, &m, &[], &mut dice) == CHUNK_END }).count();
        assert!((20..65).contains(&n), "{n}");
    }
    #[test] fn words_are_cut_by_rank_and_by_chance() {
        let seen = |m: &Manner, said: &[u32]| { let mut dice = Dice::new(3); (0..300).map(|_| { let mut l = flat(); for (i, p) in [0.5f32, 0.3, 0.1, 0.06, 0.04].iter().enumerate() { l[i + 10] = p.ln(); } draw(&mut l, m, said, &mut dice) }).collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>() };
        let m = Manner { temp: 1.0, ..Manner::default() };
        // 0.5 + 0.3 is 0.8: the third begins there, and as at the authors' the first one past the line stays only if the sum before it is not above the line
        assert_eq!(seen(&Manner { top_p: 0.79, ..m.clone() }, &[]), [10, 11]);
        assert_eq!(seen(&Manner { top_p: 0.85, ..m.clone() }, &[]), [10, 11, 12]);
        assert_eq!(seen(&Manner { top_p: 1.0, top_k: 2, ..m.clone() }, &[]), [10, 11]);
        assert_eq!(seen(&Manner { top_p: 0.1, ..m.clone() }, &[]), [10]);
        // a word that was said is made less likely, which for a score below zero means a larger one
        assert_eq!(seen(&Manner { top_p: 0.1, again: 3.0, ..m.clone() }, &[10]), [11]);
        assert_eq!(seen(&Manner { top_p: 0.1, again: 3.0, window: 1, ..m }, &[10, 99]), [10], "out of the window");
    }
    #[test] fn some_tokens_are_never_drawn() {
        for temp in [0.0, 0.7] {
            let mut l = flat();
            for t in NEVER { l[t as usize] = 50.0; }
            l[42] = 0.0;
            never(&mut l);
            assert_eq!(draw(&mut l, &Manner { temp, ..Manner::default() }, &[], &mut Dice::new(0)), 42);
        }
    }
    #[test] fn whole_seconds_are_forgotten() {
        let v = |x: &[usize]| x.iter().copied().collect::<VecDeque<_>>();
        assert_eq!(oldest(&v(&[20, 37, 54, 71, 88, 105]), 30), Some(68)); // four seconds of 17
        assert_eq!(oldest(&v(&[20, 40, 60]), 5), Some(20));
        assert_eq!(oldest(&v(&[20, 41, 62]), 10), Some(20), "none fits: a token of the first stays");
        assert_eq!(oldest(&v(&[20]), 10), None);
        assert_eq!(oldest(&v(&[]), 10), None);
    }
    #[test] fn letters_wait_until_they_are_whole() {
        let mut b = "a\u{17c}".as_bytes()[..2].to_vec();
        assert_eq!(whole_letters(&mut b, false), "a");
        b.push("\u{17c}".as_bytes()[1]);
        assert_eq!(whole_letters(&mut b, false), "\u{17c}");
        assert!(b.is_empty());
    }
}
