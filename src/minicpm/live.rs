// A live conversation in the engine: passes that hear and see, and a context that lets go of its oldest seconds. Included by mod.rs after graph.rs.
// What was heard or seen takes the place of words. A second of sound is read in passes of up to six tokens, the same ones that write an answer: it brings only 16
// tokens or so, and to read them as a prompt costs more. With a picture there are 85, and a prompt is the faster way, above all if many experts are not in VRAM.
use super::ears::{Ears, Line};

/// Passes that may be on their way while the next ones are queued. Their words have to fit into the smallest chunk.
const PAPERS: usize = 256 / VT;
/// `scratch`: what ears and eyes work with, behind the line's memory. `base`: tokens of the chat before the conversation. `sent`, `over`: passes. The last three lie in page-locked RAM.
struct Hearing { line: Line, scratch: Ptr, positions: usize, base: usize, cursor: Cursor, sent: u64, over: u64, paper: usize, embeds: *mut f32, places: *mut [u32; 2], scores: *mut f32 }
/// Page-locked memory of all conversations there will be: once it is there it stays.
static PAPER: Mutex<Option<[usize; 3]>> = Mutex::new(None);

impl Engine {
    fn live(&mut self) -> Option<&mut dyn crate::run::Live> { (self.chats.len() == 1 && self.win == 0).then_some(self as _) }
}
impl crate::run::Live for Engine {
    fn live_begin(&mut self, eyes: Option<&std::path::Path>, positions: usize, frame: Option<&Picture>) -> Result<usize, String> {
        let blocks = positions.div_ceil(KV_POS);
        let work = Ears::room_live().max(frame.map_or(0, |p| Eyes::room(p)));
        let bytes = (Line::ROOM + work).next_multiple_of(2 << 20);
        if blocks * self.kvb + bytes + self.sizes.at(self.fewest()) > self.arena_len { return Err("there is not enough VRAM for a live conversation".into()); }
        if self.eyes.is_none() { self.eyes = Some(Eyes::load(eyes.ok_or("there are no ears")?, self.opt.eyes_memory)?); }
        self.eyes.as_mut().unwrap().wake(frame.is_some())?;
        self.wait_service();
        self.lasting = (blocks, bytes);
        let len = self.tokens.len();
        self.fit_kv(len + 1);
        let [embeds, places, scores] = *PAPER.lock().unwrap().get_or_insert_with(|| [hip::host_alloc(PAPERS * VT * H * 4, false) as usize, hip::host_alloc(PAPERS * VT * 8, true) as usize, hip::host_alloc(VOCAB * 4, false) as usize]);
        let at = self.floor();
        let mut cursor = Cursor::default();
        for &t in &self.tokens { cursor.step(t); }
        // the slots that are empty now take experts at the next passes
        self.near.hearing = Some(Hearing { line: Line::new(at), scratch: at + Line::ROOM as Ptr, positions, base: len, cursor, sent: 0, over: 0, paper: 0, embeds: embeds as _, places: places as _, scores: scores as _ });
        Ok(blocks * self.kvb + bytes)
    }
    fn live_end(&mut self) {
        if self.near.hearing.is_none() { return; }
        self.wait_service();
        self.main.sync();
        let base = self.near.hearing.take().unwrap().base;
        self.lasting = (0, 0);
        self.go_back(base);
        self.turned();
        let len = self.tokens.len();
        self.fit_kv(len + 1);
        self.finish_swap();
    }
    fn live_wants(&self) -> usize { self.near.hearing.as_ref().map_or(0, |h| h.line.live.wants()) }
    fn live_hear(&mut self, part: &[f32]) -> Result<Vec<f32>, String> {
        let h = self.near.hearing.as_mut().ok_or("nobody is listening")?;
        self.eyes.as_mut().unwrap().hear(&mut h.line, part, h.scratch, self.main, self.copy, &self.ferry)
    }
    fn live_see(&mut self, p: &Picture) -> Result<(), String> {
        let h = self.near.hearing.as_ref().ok_or("nobody is watching")?;
        if Eyes::room(p) > self.lasting.1 - Line::ROOM { return Err("this picture is larger than the first one of the conversation".into()); }
        self.eyes.as_mut().unwrap().read(p, h.scratch, self.main, self.copy, &self.ferry)
    }
    fn live_awake(&mut self, on: bool) {
        if on { return self.service(true); }
        self.wait_service();
        self.main.sync();
        self.service(false);
    }
    fn live_read(&mut self, ids: &[u32], seen: &[(usize, &[f32])], marks: &[(usize, u32)], scores: bool) -> Result<&[f32], String> {
        let mut h = self.near.hearing.take().ok_or("no live conversation")?;
        let (pos0, n) = (self.tokens.len(), ids.len());
        // every stand-in needs what it stands for, and each of them only once
        let stands = ids.iter().filter(|&&t| word(t) != t).count();
        let ok = n > 0 && pos0 + n <= h.positions && seen.iter().map(|x| x.1.len()).sum::<usize>() == (stands - marks.len().min(stands)) * H && marks.iter().all(|m| m.0 < n && word(ids[m.0]) != ids[m.0] && word(m.1) == m.1) && seen.iter().all(|x| x.1.len() % H == 0 && x.0 + x.1.len() / H <= n && ids[x.0..x.0 + x.1.len() / H].iter().all(|&t| word(t) != t));
        if !ok { self.near.hearing = Some(h); return Err(format!("{n} tokens do not fit behind {pos0}, or something is missing that was heard or seen")); }
        // what was heard and seen stands in front, where there is paper for it; the result of a tool may follow, as long as it likes
        if n >= prompt_from() && seen.iter().all(|x| x.0 + x.1.len() / H <= PAPERS * VT) && scores {
            let (r, to) = (self.live_prompt(&mut h, ids, seen, marks), h.scores);
            self.near.hearing = Some(h);
            return r.map(|_| unsafe { std::slice::from_raw_parts(to as *const f32, VOCAB) });
        }
        let mut at = 0;
        while at < n {
            if h.sent - h.over == PAPERS as u64 { self.main.sync(); h.over = h.sent; }
            let k = (n - at).min(self.states - 1);
            let (paper, part, pos) = (h.paper % PAPERS * VT, &ids[at..at + k], pos0 + at);
            h.paper += 1;
            for (i, &t) in part.iter().enumerate() { unsafe { *self.h_ids.add(paper + i) = word(t) }; }
            for m in marks.iter().filter(|m| m.0 >= at && m.0 < at + k) { unsafe { *self.h_ids.add(paper + m.0 - at) = m.1 }; }
            let places: Vec<[u32; 2]> = part.iter().map(|&t| h.cursor.step(t)).collect();
            self.near.instead.clear();
            for &(first, v) in seen {
                let (a, b) = (first.max(at), (first + v.len() / H).min(at + k));
                if a >= b { continue; }
                let to = unsafe { h.embeds.add((paper + a - at) * H) };
                unsafe { std::ptr::copy_nonoverlapping(v[(a - first) * H..].as_ptr(), to, (b - a) * H) };
                self.near.instead.push((a - at, p(to), b - a));
            }
            // pictures have a table of places, anything else counts on
            let end = (pos + k) as i32;
            self.placed = if part.iter().any(|&t| t >> 31 == 1 && t >> 22 & 511 != 511) || self.near.within {
                unsafe { std::ptr::copy_nonoverlapping(places.as_ptr(), h.places.add(paper), k) };
                (p(unsafe { h.places.add(paper) }).wrapping_sub((pos * 8) as Ptr), end, end - h.cursor.next() as i32)
            } else { (0, 0, pos as i32 - places[0][0] as i32) };
            self.near.within = h.cursor.within();
            self.swap_in(h.sent, h.over, true);
            let last = at + k == n;
            let step = self.step;
            self.pass(p(self.h_ids) + (paper * 4) as Ptr, pos, k, None, scores && last);
            h.sent += 1;
            self.near.instead.clear();
            self.tokens.extend_from_slice(part);
            if scores && last {
                self.main.sync(); // a copy queued right after an event record can overtake the kernels before it
                self.main.copy_d2h(h.scores as _, self.logits_at(step, k, k - 1), VOCAB * 4);
                self.main.sync();
                h.over = h.sent;
            }
            at += k;
        }
        self.last_n = 0;
        let v: &[f32] = if scores { unsafe { std::slice::from_raw_parts(h.scores, VOCAB) } } else { &[] };
        self.near.hearing = Some(h);
        if self.svc.lost.load(Acquire) { return Err("the drive with the model file did not deliver an expert in time".into()); }
        if v.iter().any(|x| !x.is_finite()) { return Err("the graphics card returned something that is no number".into()); }
        Ok(v)
    }
    fn live_room(&self) -> (usize, usize) { (self.tokens.len(), self.near.hearing.as_ref().map_or(0, |h| h.positions)) }
    fn live_forget(&mut self, from: usize, n: usize) {
        let len = self.tokens.len();
        assert!(n % 4 == 0 && n > 0 && from + n <= len && self.near.hearing.as_ref().is_some_and(|h| from >= h.base));
        self.main.sync();
        // with PYROCLAST_SUMS every number is compared before and after
        let check = std::env::var_os("PYROCLAST_SUMS").is_some();
        let before = if check { self.live_context() } else { vec![] };
        // 1024 bytes of keys and as many of values for a position, the latter four positions together
        let at = |layer: usize, half: usize, p: usize| self.kv_end - ((p / KV_POS + 1) * self.kvb) as Ptr + (layer * self.kv_layer + (half * KV_POS + p % KV_POS) * 1024) as Ptr;
        let whole = from.next_multiple_of(4);
        for layer in 0..ATTN {
            if whole > from && from + n < len {
                // the four that `from` is among: those before it stay
                let q = from & !3;
                let (mut a, b) = (grab(self.main, at(layer, 1, q), 4096), grab(self.main, at(layer, 1, q + n), 4096));
                for i in (0..4096).step_by(2) { if i / 2 % 4 >= from % 4 { a[i..i + 2].copy_from_slice(&b[i..i + 2]); } }
                self.main.copy_h2d(at(layer, 1, q), a.as_ptr(), 4096);
                self.main.sync();
            }
            for half in 0..2 {
                let (mut to, end) = (if half == 0 { from } else { whole }, len.next_multiple_of(4) - n);
                while to < end {
                    let src = to + n;
                    let k = (end - to).min(KV_POS - to % KV_POS).min(KV_POS - src % KV_POS).min(n);
                    self.main.copy_d2d(at(layer, half, to), at(layer, half, src), k * 1024);
                    to += k;
                }
            }
        }
        self.main.sync();
        self.tokens.drain(from..from + n);
        if check {
            let after = self.live_context();
            let bad = after.iter().enumerate().filter(|(p, x)| **x != before[if *p < from { *p } else { p + n }]).count();
            assert!(bad == 0 && after.len() == len - n, "{bad} of {} positions changed when {n} were forgotten", after.len());
            eprintln!("  {n} tokens from {from} on were forgotten: the {} others have the same keys and values", after.len());
        }
    }
}
/// So many tokens are read as a prompt.
fn prompt_from() -> usize { static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *N.get_or_init(|| std::env::var("PYROCLAST_LIVE_PROMPT").ok().and_then(|x| x.parse().ok()).unwrap_or(40)) }
impl Engine {
    /// The same as `live_read`, as a prompt.
    fn live_prompt(&mut self, h: &mut Hearing, ids: &[u32], seen: &[(usize, &[f32])], marks: &[(usize, u32)]) -> Result<(), String> {
        self.wait_service();
        self.finish_swap();
        self.main.sync();
        self.service(false);
        self.near.instead = seen.iter().map(|&(first, v)| {
            let to = unsafe { h.embeds.add(first * H) };
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), to, v.len()) };
            (first, p(to), v.len() / H)
        }).collect();
        (self.near.marks, self.near.from) = (marks.to_vec(), Some(h.cursor));
        let (to, mut fine) = (h.scores, true);
        self.prefill(ids, Some((ids.len() - 1, &mut |l: &[f32]| { fine = l.iter().all(|x| x.is_finite()); unsafe { std::ptr::copy_nonoverlapping(l.as_ptr(), to, VOCAB) }; })));
        self.near.instead.clear();
        self.near.marks.clear();
        self.near.from = None;
        for &t in ids { h.cursor.step(t); }
        self.near.within = h.cursor.within();
        h.over = h.sent;
        self.service(true);
        if !fine { return Err("the graphics card returned something that is no number".into()); }
        Ok(())
    }
    /// The keys and values of every position, of all layers, as they lie in the context: for a check.
    fn live_context(&self) -> Vec<Vec<u8>> {
        let len = self.tokens.len();
        let blocks: Vec<Vec<u8>> = (0..len.div_ceil(KV_POS)).map(|b| grab(self.main, self.kv_end - ((b + 1) * self.kvb) as Ptr, self.kvb)).collect();
        (0..len).map(|p| {
            let (b, i) = (&blocks[p / KV_POS], p % KV_POS);
            (0..ATTN).flat_map(|l| {
                let layer = &b[l * self.kv_layer..];
                let four = &layer[(KV_POS + i / 4 * 4) * 1024..][..4096];
                layer[i * 1024..][..1024].iter().copied().chain(four.chunks_exact(8).flat_map(move |x| [x[i % 4 * 2], x[i % 4 * 2 + 1]]))
            }).collect()
        }).collect()
    }
}
