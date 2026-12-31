// MiniCPM-o's picture reader: 27 layers over patches of 14 x 14 pixels. After layer 6 the patches of every 2 x 2 look at each other and become one, and
// after the last layer again, so that a token stands for 56 x 56 pixels. The overview and all tiles of a picture are read together, each layer's
// weights travel to the card once for all of them; a patch only sees those of its own tile. Weights and buffers as in Qwen4's reader (qwen4/eyes.rs),
// whose kernels do most of the work. All values between the layers are f32.
use super::model::H;
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Events, Ferry, Kernel, Module, Ptr, Stream};
use super::ears::{self, Ears};
use crate::picture::{as_bf16, floats_as, put_floats, EyesMemory, Kind, Picture, Reader, Weights};
use std::path::{Path, PathBuf};

const D: usize = 1152;
const F: usize = 4304;
const FP: usize = 4320; // the same, filled up with zeros to what the matrix units take
const F4: usize = 17216; // the middle of the step that makes one patch of four
const HEADS: usize = 16;
const SPLIT: usize = HEADS * 128; // room per head; 72 are used
const LAYERS: usize = 27;
const JOIN: usize = 7; // layers before four patches become one
const SIDE: usize = 70; // the learned places form a square
const PX: usize = 3 * 14 * 14;
const PXP: usize = PX.next_multiple_of(32);
const FREQS: usize = 18;
const QUERIES: usize = 256; // patches per attention batch
const PART: usize = 1024; // patches they look at per workgroup
const MLP: usize = 2048; // patches per pass of the wide layers
const FOURS: usize = 512; // the same where four become one

#[repr(C)] #[derive(Clone, Copy)] pub(super) struct Norm { pub x: Ptr, pub w: Ptr, pub y: Ptr, pub n: i32, pub eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] pub(super) struct Mul { pub w: Ptr, pub x: Ptr, pub add: Ptr, pub y: Ptr, pub t: i32, pub k: i32, pub n: i32, pub gelu: i32, pub bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, q: Ptr, k: Ptr, v: Ptr, n: i32, np: i32, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] pub(super) struct Act { pub x: Ptr, pub exact: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Window { x: Ptr, y: Ptr, gw: i32, pad: i32 }

/// Names in the file, one under the other in memory, inputs, outputs of each; inputs and outputs in memory are filled up to multiples of 32. The file
/// calls the first matrix of a feed-forward "down" and the second "up".
pub(super) type Part = (&'static [&'static str], usize, usize);
const PARTS: [Part; 4] = [(&["attn_q", "attn_k", "attn_v"], D, D), (&["attn_out"], D, D), (&["ffn_down"], D, F), (&["ffn_up"], F, D)];
const ENDS: [Part; 7] = [(&["v.patch_embd"], PX, D), (&["v.vit_merger.attn_q", "v.vit_merger.attn_k", "v.vit_merger.attn_v"], D, D), (&["v.vit_merger.attn_out"], D, D),
    (&["v.vit_merger.ds_ffn_up"], 4 * D, F4), (&["v.vit_merger.ds_ffn_down"], F4, D), (&["mm.up"], 4 * D, 4 * D), (&["mm.down"], 4 * D, H)];
const NORMS: [(&str, usize); 4] = [("v.vit_merger.ln1", D), ("v.vit_merger.ds_ln", 4 * D), ("v.post_ln", D), ("mm.input_norm", 4 * D)];
pub(super) const fn full(n: usize) -> usize { n.next_multiple_of(32) }
pub(super) const fn rows(p: Part) -> usize { full(p.2) * p.0.len() }
pub(super) const fn bytes(p: Part) -> usize { full(p.1) * rows(p) * 2 + rows(p) * 4 }
/// Matrices and what they add, one after another, then the norms.
const LAYER: usize = bytes(PARTS[0]) + bytes(PARTS[1]) + bytes(PARTS[2]) + bytes(PARTS[3]) + 4 * D * 4;
const fn before(part: usize) -> usize { let (mut i, mut at) = (0, 0); while i < part { at += bytes(ENDS[i]); i += 1; } at }
const TAIL: usize = before(7) + 2 * (D + 4 * D + D + 4 * D) * 4;

pub struct Sight { w: Weights, places: Vec<f32>, eps: f32, k: Kernels }
unsafe impl Send for Sight {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, gemm: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, fold: Kernel, act: Kernel, window: Kernel, norm4: Kernel, mean: Kernel }

/// The working memory for a picture: where each buffer begins, and where all end.
struct Room { layers: [Ptr; 2], tail: Ptr, x: Ptr, h: Ptr, q: Ptr, k: Ptr, v: Ptr, wide: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, rot: Ptr, end: Ptr }
impl Room {
    /// `n`: patches of all tiles; `most`: of the largest.
    fn new(at: Ptr, n: usize, most: usize, side: usize) -> Room {
        let (mut at, np) = (at, most.next_multiple_of(32));
        let mut get = |n: usize| { let p = at; at += n.next_multiple_of(4096) as Ptr; p };
        let split = np * SPLIT * 4;
        let mut r = Room { layers: [get(LAYER), get(LAYER)], tail: get(TAIL), x: get(n * D * 4), h: get(n * D * 4), q: get(split), k: get(split), v: get(split),
            wide: get((n * PXP * 4).max(most * 3 * D * 4).max(n.min(MLP) * FP * 4).max(FOURS.min(n / 4) * (F4 + 4 * D) * 4 + 4096).max(n * D * 2)),
            s: get(HEADS * QUERIES * np * 4), p: get(HEADS * QUERIES * np * 4), z: get(HEADS * QUERIES * 4), part: get(HEADS * QUERIES * np.div_ceil(PART) * 128 * 4), rot: get(side * FREQS * 8), end: 0 };
        r.end = at;
        r
    }
    fn of(at: Ptr, p: &Picture) -> Room {
        let t = p.tiles();
        Room::new(at, t.iter().map(|t| t.0 * t.1).sum(), t.iter().map(|t| t.0 * t.1).max().unwrap(), t.iter().map(|t| t.0.max(t.1)).max().unwrap())
    }
}

/// The matrices and the norms of piece `i` (see `picture::Weights`).
fn contents(i: usize) -> (Vec<(Vec<String>, Part)>, Vec<(String, usize)>) {
    let name = |s: &str| if i < LAYERS { format!("v.blk.{i}.{s}") } else { s.to_string() };
    let of = |parts: &[Part]| parts.iter().map(|p| (p.0.iter().map(|s| name(s)).collect(), *p)).collect();
    if i < LAYERS { (of(&PARTS), vec![(name("ln1"), D), (name("ln2"), D)]) } else { (of(&ENDS), NORMS.map(|(n, k)| (n.to_string(), k)).into()) }
}
pub(super) fn matrix<'a>(g: &'a Gguf, name: &str, p: Part) -> Result<&'a gguf::Tensor, String> {
    let t = g.tensor(&format!("{name}.weight"))?;
    if ![gguf::BF16, gguf::F16].contains(&t.ty) || t.count() != p.1 * p.2 || t.dims.last() != Some(&p.2) { return Err(format!("{name}: unexpected type or size")); }
    Ok(t)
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
            for (o, row) in w[j * one * k * 2..].chunks_exact_mut(k * 2).zip(as_bf16(g.read(t, 0, t.count(), buf)?, t.ty, name)?.chunks_exact(p.1 * 2)) { o[..row.len()].copy_from_slice(row); }
            put_floats(&mut add[j * one * 4..], &floats_as(g, &format!("{name}.bias"), p.2)?);
        }
        at += bytes(p);
    }
    for (name, n) in norms { for s in ["weight", "bias"] { put_floats(&mut to[at..at + n * 4], &floats_as(g, &format!("{name}.{s}"), n)?); at += n * 4; } }
    Ok(())
}

impl Reader for Sight {
    fn load(file: &Path, memory: EyesMemory) -> Result<Sight, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        let joins = matches!(g.meta.get("clip.vision.wa_layer_indexes"), Some(gguf::Value::Ints(v)) if v[..] == [JOIN as i64 - 1]);
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("projector.scale_factor")) != (LAYERS, D, F, HEADS, 14, 4) || !joins {
            return Err(format!("{} is not the picture reader of MiniCPM-o 5.5", file.display()));
        }
        for (matrices, norms) in (0..=LAYERS).map(contents) {
            for (names, p) in &matrices { for n in names { matrix(&g, n, *p)?; if g.tensor(&format!("{n}.bias"))?.count() != p.2 { return Err(format!("{n}.bias: unexpected size")); } } }
            for (n, k) in &norms { for s in ["weight", "bias"] { if g.tensor(&format!("{n}.{s}"))?.count() != *k { return Err(format!("{n}.{s}: unexpected size")); } } }
        }
        let w = Weights::load(file, memory, [LAYERS, LAYER, TAIL], Box::new(fill))?;
        let places = floats_as(&g, "v.position_embd.weight", SIDE * SIDE * D)?;
        let (theirs, ours) = (Module::load(hip::gpu().qwen4a())?, Module::load(hip::gpu().minicpm())?);
        let (k, e) = (|n: &str| theirs.get(n), |n: &str| ours.get(n));
        let k = Kernels { norm: k("v_norm"), gemm: k("v_gemm"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), fold: k("v_fold"), act: k("v_act"), window: e("e_window"), norm4: e("e_norm4"), mean: e("e_mean") };
        std::mem::forget((theirs, ours));
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Sight { w, places, eps, k })
    }
    fn room(p: &Picture) -> usize { Room::of(0, p).end as usize }
    fn read(&mut self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if pic.seen().is_some() { return Ok(()); }
        let (r, k, eps) = (Room::of(at, pic), self.k, self.eps);
        // (first patch, across, patches) of every tile
        let mut tiles: Vec<(usize, usize, usize)> = vec![];
        for (w, h) in pic.tiles() { tiles.push((tiles.last().map_or(0, |t| t.0 + t.2), w, w * h)); }
        let mut n: usize = tiles.iter().map(|t| t.2).sum();
        // the learned places, and the patches filled up with zeros
        let (mut x, mut px) = (Vec::with_capacity(n * D), vec![0f32; n * PXP]);
        for &(_, w, all) in &tiles { let h = all / w; for i in 0..all { let p = i / w * SIDE / h * SIDE + i % w * SIDE / w; x.extend_from_slice(&self.places[p * D..][..D]); } }
        pic.with_patches(|p| for (o, p) in px.chunks_exact_mut(PXP).zip(p.chunks_exact(PX)) { o[..PX].copy_from_slice(p); });
        let side = tiles.iter().map(|t| t.1.max(t.2 / t.1)).max().unwrap();
        let still: Vec<f32> = [1.0, 0.0].repeat(side * FREQS); // this reader turns nothing: cos 1, sin 0
        main.copy_h2d(r.x, x.as_ptr() as _, x.len() * 4);
        main.copy_h2d(r.wide, px.as_ptr() as _, px.len() * 4);
        main.copy_h2d(r.rot, still.as_ptr() as _, still.len() * 4);
        main.zero(r.v, (r.wide - r.v) as usize); // columns that no patch has weigh nothing, but they must be numbers
        main.sync();
        self.w.send(LAYERS, r.tail, &main, &copy, ferry)?;
        copy.sync();
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let f = |p: Ptr, floats: usize| p + (floats * 4) as Ptr;
        // part `m` at `w` for t patches: to y, or added to `add`
        let mul = |m: Part, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr| {
            let (i, o) = (full(m.1), rows(m));
            main.launch(k.gemm, (g(t, 128), g(o, 128)), 256, &Mul { w, x, add, y, t: t as i32, k: i as i32, n: o as i32, gelu: 0, bias: w + (i * o * 2) as Ptr });
        };
        let end = |i: usize| r.tail + before(i) as Ptr;
        let norms = |i: usize| f(end(7), NORMS[..i].iter().map(|n| 2 * n.1).sum());
        let norm = |x: Ptr, w: Ptr, y: Ptr, n: usize| main.launch(k.norm, (n as u32, 1), 128, &Norm { x, w, y, n: D as i32, eps });
        let norm4 = |x: Ptr, w: Ptr, y: Ptr, n: usize| main.launch(k.norm4, (n as u32, 1), 256, &Norm { x, w, y, n: 4 * D as i32, eps });
        let act = |x: Ptr, n: usize, exact: bool| main.launch(k.act, (g(n, 1024), 1), 256, &Act { x, exact: exact as i32 }); // the last group may run on into the rest of its 4096-byte page, which is free
        mul(ENDS[0], end(0), n, r.wide, 0, r.x);
        let ev = Events::<4>::new();
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, r.layers[l % 2]);
            copy.wait_event(ev.0[2 + i]);
            self.w.send(l, w, &main, &copy, ferry)?;
            copy.record(ev.0[i]);
            main.wait_event(ev.0[i]);
            let mut at = w;
            let mat: [Ptr; 4] = PARTS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
            for &(from, across, n) in &tiles {
                let (x, np) = (f(r.x, from * D), n.next_multiple_of(32));
                norm(x, at, r.h, n);
                mul(PARTS[0], mat[0], n, r.h, r.wide, 0);
                main.launch(k.split, (n as u32, 1), 256, &Split { x: r.wide, rot: r.rot, q: r.q, k: r.k, v: r.v, n: n as i32, np: np as i32, gw: across as i32 });
                for q0 in (0..n).step_by(QUERIES) {
                    let cnt = QUERIES.min(n - q0);
                    let a = Look { q: r.q, k: r.k, v: r.v, s: r.s, p: r.p, z: r.z, part: r.part, o: r.h, n: n as i32, np: np as i32, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32 };
                    main.launch(k.dot, ((HEADS * QUERIES / 128) as u32, g(n, 128)), 256, &a);
                    main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                    main.launch(k.val, ((HEADS * QUERIES / 128) as u32, a.parts as u32), 256, &a);
                    main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &a);
                }
                mul(PARTS[1], mat[1], n, r.h, 0, x);
            }
            norm(r.x, f(at, 2 * D), r.h, n);
            for o in (0..n).step_by(MLP) {
                let c = MLP.min(n - o);
                mul(PARTS[2], mat[2], c, f(r.h, o * D), r.wide, 0);
                act(r.wide, c * FP, false);
                mul(PARTS[3], mat[3], c, r.wide, 0, f(r.x, o * D));
            }
            main.record(ev.0[2 + i]);
            if l + 1 != JOIN { continue; }
            for &(from, across, n) in &tiles {
                let x = f(r.x, from * D);
                norm(x, norms(0), r.h, n);
                mul(ENDS[1], end(1), n, r.h, r.wide, 0);
                main.launch(k.window, ((n / 4) as u32, HEADS as u32), 96, &Window { x: r.wide, y: r.h, gw: across as i32, pad: 0 });
                mul(ENDS[2], end(2), n, r.h, 0, x);
            }
            self.fold(main, &r, &tiles);
            n /= 4;
            for o in (0..n).step_by(FOURS) {
                let (c, x) = (FOURS.min(n - o), f(r.h, o * 4 * D));
                let middle = r.wide + (FOURS.min(n) * 4 * D * 4).next_multiple_of(4096) as Ptr; // on a page of its own: see `act`
                norm4(x, norms(1), r.wide, c);
                mul(ENDS[3], end(3), c, r.wide, middle, 0);
                act(middle, c * F4, false);
                mul(ENDS[4], end(4), c, middle, f(r.x, o * D), 0);
                main.launch(k.mean, (c as u32, 1), 128, &Norm { x, w: 0, y: f(r.x, o * D), n: 0, eps });
            }
            for t in &mut tiles { *t = (t.0 / 4, t.1 / 2, t.2 / 4); }
        }
        // four become one once more, then the model's own width
        norm(r.x, norms(2), r.h, n);
        main.sync();
        let r = Room { x: r.h, h: r.x, ..r };
        self.fold(main, &r, &tiles);
        n /= 4;
        norm4(r.h, norms(3), r.wide, n);
        mul(ENDS[5], end(5), n, r.wide, r.h, 0);
        act(r.h, n * 4 * D, true);
        mul(ENDS[6], end(6), n, r.h, r.wide, 0);
        let mut out = vec![0f32; n * H];
        main.sync();
        main.copy_d2h(out.as_mut_ptr() as _, r.wide, out.len() * 4);
        main.sync();
        copy.sync();
        pic.set_seen(out);
        drop(pic.take_patches());
        Ok(())
    }
}
impl Sight {
    /// The four patches of every 2 x 2 of the tiles one after the other: from x to h.
    fn fold(&self, main: Stream, r: &Room, tiles: &[(usize, usize, usize)]) {
        for &(from, across, n) in tiles { let at = (from * D * 4) as Ptr; main.launch(self.k.fold, ((n / 4) as u32, 1), 128, &Fold { x: r.x + at, y: r.h + at, gw: across as i32 }); }
    }
}

/// Eyes and ears, as the engine knows them. Each is loaded when there is something for it.
pub struct Eyes { sight: Option<Sight>, ears: Option<Ears>, file: PathBuf, memory: EyesMemory }
impl Eyes {
    fn ears(&mut self) -> Result<&mut Ears, String> {
        if self.ears.is_none() { self.ears = Some(Ears::load(ears::FILE.get().ok_or("there are no ears")?, self.memory)?); }
        Ok(self.ears.as_mut().unwrap())
    }
    /// Loads what a live conversation needs, so that its first second does not wait for that.
    pub fn wake(&mut self, sight: bool) -> Result<(), String> {
        if sight && self.sight.is_none() { self.sight = Some(Sight::load(&self.file, self.memory)?); }
        self.ears().map(|_| ())
    }
    /// One more second of a live recording.
    pub fn hear(&mut self, line: &mut ears::Line, part: &[f32], at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<Vec<f32>, String> { self.ears()?.hear(line, part, at, main, copy, ferry) }
}
impl Reader for Eyes {
    fn load(file: &Path, memory: EyesMemory) -> Result<Eyes, String> { Ok(Eyes { sight: None, ears: None, file: file.into(), memory }) }
    fn room(p: &Picture) -> usize { if p.kind == Kind::Sound { Ears::room(p) } else { Sight::room(p) } }
    fn read(&mut self, p: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if p.kind == Kind::Sound {
            return self.ears()?.read(p, at, main, copy, ferry);
        }
        if self.sight.is_none() { self.sight = Some(Sight::load(&self.file, self.memory)?); }
        self.sight.as_mut().unwrap().read(p, at, main, copy, ferry)
    }
}
