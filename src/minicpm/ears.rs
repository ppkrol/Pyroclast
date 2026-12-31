// MiniCPM-o's ears: Whisper's 24 layers over a recording's frames (sound.rs), 50 steps a second, of which five become a token. A step looks at all that
// was said before it in its piece of 30 seconds, and at the rest of its own second. So a recording can also be heard live, second by second: what the steps
// had to say (keys and values) stays on the card for those that follow. Like the picture reader, the ears borrow VRAM while they listen, and each
// layer's weights travel to the card once. All values are f32.
use super::eyes::{bytes, full, matrix, rows, Act, Mul, Norm, Part};
use super::model::H;
use super::sound::{self, Live, MELS, PIECE};
use crate::gguf::{Aligned, Gguf, Value};
use crate::hip::{self, Events, Ferry, Kernel, Module, Ptr, Stream};
use crate::picture::{as_bf16, floats_as, put_floats, EyesMemory, Kind, Picture, Reader, Weights};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The ears' file, where there is one.
pub static FILE: OnceLock<PathBuf> = OnceLock::new();

const D: usize = 1024;
const F: usize = 4096;
const HEADS: usize = 16;
const LAYERS: usize = 24;
const STEPS: usize = 1500; // of a piece: there are places for no more
const SECOND: usize = 50;
const MLP: usize = 2048; // steps per pass of the wide layers

#[repr(C)] #[derive(Clone, Copy)] struct Row { x: Ptr, p: Ptr, y: Ptr, n: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, kv: Ptr, y: Ptr, n: i32, past: i32, block: i32, pad: i32 }

const PARTS: [Part; 5] = [(&["attn.query"], D, D), (&["attn.key", "attn.value"], D, D), (&["attn.out"], D, D), (&["mlp.0"], D, F), (&["mlp.2"], F, D)];
/// A convolution over three steps is a product with the three in a row.
const ENDS: [Part; 4] = [(&["encoder.conv1"], 3 * MELS, D), (&["encoder.conv2"], 3 * D, D), (&["audio_projector.linear1"], D, H), (&["audio_projector.linear2"], H, H)];
const LAYER: usize = bytes(PARTS[0]) + bytes(PARTS[1]) + bytes(PARTS[2]) + bytes(PARTS[3]) + bytes(PARTS[4]) + 4 * D * 4;
const TAIL: usize = bytes(ENDS[0]) + bytes(ENDS[1]) + bytes(ENDS[2]) + bytes(ENDS[3]) + 2 * D * 4;
/// Keys and values of a live recording: of all layers, for all steps there are places for.
const KEPT: usize = LAYERS * STEPS * 2 * D * 4;

pub struct Ears { w: Weights, places: Vec<f32>, k: Kernels }
unsafe impl Send for Ears {}
#[derive(Clone, Copy)]
struct Kernels { gemm: Kernel, act: Kernel, norm: Kernel, three: Kernel, place: Kernel, relu: Kernel, five: Kernel, look: Kernel }

/// The working memory: where each buffer begins, and where all end.
struct Room { layers: [Ptr; 2], tail: Ptr, x: Ptr, h: Ptr, mel: Ptr, places: Ptr, q: Ptr, kv: Ptr, wide: Ptr, end: Ptr }
impl Room {
    /// `steps`: of all pieces.
    fn new(at: Ptr, steps: usize) -> Room {
        let mut at = at;
        let mut get = |n: usize| { let p = at; at += n.next_multiple_of(4096) as Ptr; p };
        let one = steps.min(STEPS + 2); // of a piece; a live one has two that are taken off again
        let mut r = Room { layers: [get(LAYER), get(LAYER)], tail: get(TAIL), x: get(steps * D * 4), h: get(steps * D * 4), mel: get(2 * one * full(3 * MELS) * 4), places: get(one * D * 4),
            q: get(one * 3 * D * 4), kv: 0, wide: get((2 * one * D).max(steps.min(MLP) * F) * 4), end: 0 };
        (r.kv, r.end) = (r.q + (one * D * 4) as Ptr, at);
        r
    }
}
fn steps(frames: usize) -> usize { frames.div_ceil(2) }

fn contents(i: usize) -> (Vec<(Vec<String>, Part)>, Vec<String>) {
    let name = |s: &str| if i < LAYERS { format!("encoder.blocks.{i}.{s}") } else { s.to_string() };
    let of = |parts: &[Part]| parts.iter().map(|p| (p.0.iter().map(|s| name(s)).collect(), *p)).collect();
    if i < LAYERS { (of(&PARTS), vec![name("attn_ln"), name("mlp_ln")]) } else { (of(&ENDS), vec!["encoder.ln_post".into()]) }
}
/// Fills a piece: every matrix with its rows filled up and what it adds behind them, then the norms.
fn fill(g: &Gguf, i: usize, to: &mut [u8], buf: &mut Aligned) -> Result<(), String> {
    to.fill(0);
    let (matrices, norms) = contents(i);
    let mut at = 0;
    for (names, p) in matrices {
        let (k, one) = (full(p.1), full(p.2));
        let (w, add) = to[at..at + bytes(p)].split_at_mut(k * rows(p) * 2);
        for (j, name) in names.iter().enumerate() {
            let t = matrix(g, name, p)?;
            let conv = name.contains("conv");
            for (o, row) in w[j * one * k * 2..].chunks_exact_mut(k * 2).zip(as_bf16(g.read(t, 0, t.count(), buf)?, t.ty, name)?.chunks_exact(p.1 * 2)) {
                if !conv { o[..row.len()].copy_from_slice(row); continue; }
                // the file has the three steps of an input side by side, here all inputs of a step are
                for (c, three) in row.chunks_exact(6).enumerate() { for s in 0..3 { o[(s * p.1 / 3 + c) * 2..][..2].copy_from_slice(&three[s * 2..][..2]); } }
            }
            if !name.ends_with("attn.key") { put_floats(&mut add[j * one * 4..], &floats_as(g, &format!("{name}.bias"), p.2)?); } // keys add nothing
        }
        at += bytes(p);
    }
    for name in norms { for s in ["weight", "bias"] { put_floats(&mut to[at..at + D * 4], &floats_as(g, &format!("{name}.{s}"), D)?); at += D * 4; } }
    Ok(())
}
/// Whether this file has the ears of MiniCPM-o 5.5, from its header alone.
pub fn usable(file: &Path) -> Result<(), String> {
    let g = Gguf::open(file)?;
    let is = |k: &str, n: usize| g.int(k) == Some(n as i64);
    if !matches!(g.meta.get("general.architecture"), Some(Value::Str(s)) if s == b"whisper") || !is("encoder_layers", LAYERS) || !is("d_model", D) || !is("encoder_ffn_dim", F) || !is("encoder_attention_heads", HEADS) || !is("audio_pool_step", 5) {
        return Err(format!("{} has not the ears of MiniCPM-o 5.5", file.display()));
    }
    for (matrices, norms) in (0..=LAYERS).map(contents) {
        for (names, p) in &matrices { for n in names { matrix(&g, n, *p)?; if !n.ends_with("attn.key") && g.tensor(&format!("{n}.bias"))?.count() != p.2 { return Err(format!("{n}.bias: unexpected size")); } } }
        for n in &norms { for s in ["weight", "bias"] { if g.tensor(&format!("{n}.{s}"))?.count() != D { return Err(format!("{n}.{s}: unexpected size")); } } }
    }
    Ok(())
}

impl Reader for Ears {
    fn load(file: &Path, memory: EyesMemory) -> Result<Ears, String> {
        usable(file)?;
        let g = Gguf::open(file)?;
        let places = floats_as(&g, "encoder.positional_embedding", STEPS * D)?;
        let w = Weights::of("ears", file, memory, [LAYERS, LAYER, TAIL], Box::new(fill))?;
        let (theirs, ours) = (Module::load(hip::gpu().qwen4a())?, Module::load(hip::gpu().minicpm())?);
        let (k, h) = (|n: &str| theirs.get(n), |n: &str| ours.get(n));
        let k = Kernels { gemm: k("v_gemm"), act: k("v_act"), norm: h("h_norm"), three: h("h_three"), place: h("h_place"), relu: h("h_relu"), five: h("h_five"), look: h("h_look") };
        std::mem::forget((theirs, ours));
        Ok(Ears { w, places, k })
    }
    fn room(p: &Picture) -> usize { Room::new(0, sound::pieces(p.fine.0).map(steps).sum()).end as usize }
    fn read(&mut self, p: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if p.seen().is_some() { return Ok(()); }
        let mut out = Err(String::new());
        p.with_patches(|mel| out = self.listen(mel, (0, 0), None, at, main, copy, ferry));
        p.set_seen(out?);
        drop(p.take_patches());
        Ok(())
    }
}
impl Ears {
    /// Tokens for these frames, piece by piece. Of the steps, `cut` are taken off at the beginning and at the end, which are there for the convolutions alone.
    /// `kept`: keys and values of the steps before these, and how many there are.
    #[allow(clippy::too_many_arguments)]
    fn listen(&mut self, mel: &[f32], cut: (usize, usize), kept: Option<(Ptr, usize)>, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<Vec<f32>, String> {
        // (first step, steps) of every piece
        let mut pieces: Vec<(usize, usize)> = vec![];
        let frames: Vec<usize> = sound::pieces(mel.len() / MELS).collect();
        for t in &frames { pieces.push((pieces.last().map_or(0, |p| p.0 + p.1), steps(*t) - cut.0 - cut.1)); }
        let all: usize = pieces.iter().map(|p| p.1).sum();
        let (r, k, past) = (Room::new(at, frames.iter().map(|t| steps(*t)).sum()), self.k, kept.map_or(0, |k| k.1));
        assert!(kept.is_none() || pieces.len() == 1 && past + all <= STEPS);
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let f = |p: Ptr, floats: usize| p + (floats * 4) as Ptr;
        let mul = |m: Part, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr| {
            let (i, o) = (full(m.1), rows(m));
            main.launch(k.gemm, (g(t, 128), g(o, 128)), 256, &Mul { w, x, add, y, t: t as i32, k: i as i32, n: o as i32, gelu: 0, bias: w + (i * o * 2) as Ptr });
        };
        let act = |x: Ptr, n: usize| main.launch(k.act, (g(n, 1024), 1), 256, &Act { x, exact: 1 });
        let row = |kernel: Kernel, x: Ptr, p: Ptr, y: Ptr, n: usize, groups: usize| main.launch(kernel, (groups as u32, 1), 256, &Row { x, p, y, n: n as i32, pad: 0 });
        let norm = |x: Ptr, w: Ptr, y: Ptr, n: usize| main.launch(k.norm, (n as u32, 1), 256, &Norm { x, w, y, n: D as i32, eps: 1e-5 });
        let mut tail = r.tail;
        let end: [Ptr; 4] = ENDS.map(|m| { let p = tail; tail += bytes(m) as Ptr; p });

        self.w.send(LAYERS, r.tail, &main, &copy, ferry)?;
        copy.sync();
        let most = pieces.iter().map(|p| p.1).max().unwrap_or(0);
        main.copy_h2d(r.places, self.places[past * D..].as_ptr() as _, most * D * 4);
        let wide = full(3 * MELS);
        for (i, t) in frames.iter().copied().enumerate() {
            let mel = &mel[i * PIECE * MELS..][..t * MELS];
            let mut three = vec![0f32; t * wide];
            for (s, o) in three.chunks_exact_mut(wide).enumerate() { for j in 0..3 { if let Some(m) = (s + j).checked_sub(1).filter(|x| *x < t) { o[j * MELS..][..MELS].copy_from_slice(&mel[m * MELS..][..MELS]); } } }
            main.copy_h2d(r.mel, three.as_ptr() as _, three.len() * 4);
            main.sync();
            mul(ENDS[0], end[0], t, r.mel, r.wide, 0);
            act(r.wide, t * D);
            row(k.three, r.wide, 0, r.q, t, steps(t));
            mul(ENDS[1], end[1], steps(t), r.q, r.h, 0);
            act(r.h, steps(t) * D);
            row(k.place, f(r.h, cut.0 * D), r.places, f(r.x, pieces[i].0 * D), 0, pieces[i].1);
        }
        let ev = Events::<4>::new();
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, r.layers[l % 2]);
            copy.wait_event(ev.0[2 + i]);
            self.w.send(l, w, &main, &copy, ferry)?;
            copy.record(ev.0[i]);
            main.wait_event(ev.0[i]);
            let mut at = w;
            let mat: [Ptr; 5] = PARTS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
            for &(from, n) in &pieces {
                let x = f(r.x, from * D);
                let kv = kept.map_or(r.kv, |k| f(k.0, l * STEPS * 2 * D));
                norm(x, at, r.h, n);
                mul(PARTS[0], mat[0], n, r.h, r.q, 0);
                mul(PARTS[1], mat[1], n, r.h, f(kv, past * 2 * D), 0);
                main.launch(k.look, (g(n, 4), HEADS as u32), 256, &Look { q: r.q, kv, y: r.h, n: n as i32, past: past as i32, block: if kept.is_some() { 0 } else { SECOND as i32 }, pad: 0 });
                mul(PARTS[2], mat[2], n, r.h, 0, x);
            }
            norm(r.x, f(at, 2 * D), r.h, all);
            for o in (0..all).step_by(MLP) {
                let c = MLP.min(all - o);
                mul(PARTS[3], mat[3], c, f(r.h, o * D), r.wide, 0);
                act(r.wide, c * F);
                mul(PARTS[4], mat[4], c, r.wide, 0, f(r.x, o * D));
            }
            main.record(ev.0[2 + i]);
        }
        norm(r.x, tail, r.h, all);
        let mut out = vec![];
        for &(from, n) in &pieces {
            if n < 5 { continue; }
            mul(ENDS[2], end[2], n, f(r.h, from * D), r.wide, 0);
            row(k.relu, r.wide, 0, r.wide, 0, n);
            mul(ENDS[3], end[3], n, r.wide, r.q, 0);
            row(k.five, r.q, 0, r.wide, 0, n / 5);
            let had = out.len();
            out.resize(had + n / 5 * H, 0f32);
            main.copy_d2h(out[had..].as_mut_ptr() as _, r.wide, n / 5 * H * 4);
            main.sync();
        }
        main.sync();
        copy.sync();
        Ok(out)
    }
    /// VRAM needed to hear a second of a live recording, besides `Line::ROOM` for as long as it lasts.
    pub fn room_live() -> usize { Room::new(0, SECOND + 2).end as usize }
    /// One more second of a live recording: ten tokens.
    pub fn hear(&mut self, line: &mut Line, part: &[f32], at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<Vec<f32>, String> {
        let first = line.live.wants() == Live::FIRST;
        let mel = line.live.hear(part);
        if line.past + SECOND + 2 >= STEPS { line.past = 0; } // the places are used up: the authors' code forgets what it has heard, too
        let out = self.listen(&mel, (!first as usize, 1), Some((line.kept, line.past)), at, main, copy, ferry)?;
        line.past += SECOND;
        Ok(out)
    }
}
/// A live recording: what the ears still have to know of it. `kept` lies on the card.
pub struct Line { pub live: Live, kept: Ptr, past: usize }
impl Line {
    pub const ROOM: usize = KEPT;
    pub fn new(kept: Ptr) -> Line { Line { live: Live::default(), kept, past: 0 } }
}

/// `pyroclast hear FILE`: the ears alone, without the language model. `live`: second by second.
pub fn hear(ears: &Path, file: &str, out: Option<&str>, live: bool, card: Option<usize>, memory: EyesMemory) -> Result<(), String> {
    let t = std::time::Instant::now();
    let pcm = sound::open(&std::fs::read(file).map_err(|e| format!("{file}: {e}"))?).map_err(|e| format!("{file}: {e}"))?;
    let p = Picture::sound(0, &pcm)?;
    println!("{:.2} s of sound -> {} frames, {} tokens, prepared in {:.0} ms", pcm.len() as f64 / sound::RATE as f64, p.fine.0, p.tokens(), t.elapsed().as_secs_f64() * 1e3);
    let save = |n: &str, v: &[f32]| match out { None => Ok(()), Some(o) => std::fs::write(format!("{o}.{n}"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{o}.{n}: {e}")) };
    hip::init(card)?;
    let need = if live { Ears::room_live() + KEPT } else { Ears::room(&p) };
    if hip::mem_info().0 < need + (1 << 30) { return Err("not enough free VRAM for this recording now".into()); }
    let mut e = Ears::load(ears, memory)?;
    println!("needs {:.2} GiB of VRAM for now", need as f64 / (1u64 << 30) as f64);
    let (at, main, copy, ferry) = (hip::try_malloc(need)?, Stream::new(), Stream::new(), Ferry::new());
    if !live {
        p.with_patches(|m| save("mel", m).unwrap_or_else(|e| eprintln!("{e}")));
        for _ in 0..2 { // the second time without warm-up
            let q = Picture::sound(0, &pcm)?;
            let t = std::time::Instant::now();
            e.read(&q, at, main, copy, &ferry)?;
            println!("heard in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            save("heard", q.seen().unwrap())?;
        }
        return Ok(());
    }
    let (mut line, mut o, mut heard, mut ms) = (Line::new(at + Ears::room_live() as Ptr), 0, vec![], vec![]);
    while o + line.live.wants() <= pcm.len() {
        let (n, t) = (line.live.wants(), std::time::Instant::now());
        heard.extend(e.hear(&mut line, &pcm[o..o + n], at, main, copy, &ferry)?);
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        o += n;
    }
    save("heard", &heard)?;
    if ms.len() > 1 { ms.remove(0); }
    ms.sort_by(f64::total_cmp);
    if let Some(worst) = ms.last() { println!("{} tokens; each second heard in {:.0} ms (half of them), {worst:.0} at most, the first not counted", heard.len() / H, ms[ms.len() / 2]); }
    Ok(())
}
impl Picture {
    /// A recording on its way to the model goes the way of a picture. `id` stands for its content.
    pub fn sound(id: u64, pcm: &[f32]) -> Result<Picture, String> {
        let mel = sound::frames(pcm);
        let n = mel.len() / MELS;
        let tokens = sound::pieces(n).map(sound::tokens).sum();
        if tokens == 0 { return Err("this recording is too short".into()); }
        Ok(Picture::ready(Kind::Sound, id, tokens, n, mel))
    }
}
