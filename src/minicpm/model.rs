// Loading MiniCPM-o 5.5's language model: with the loader of src/qwen4/model.rs, as a file "in any of the common formats" (`Sort::Any`). Every
// matrix stays in the format of the file, nothing is rounded.
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Ptr, Stream};
use crate::mem;
use crate::qwen4::kq::{self, Sort};
use crate::qwen4::model::{run, run_all, Job, Loader};
use crate::qwen4::{any, maths};
use crate::store::{Sizes, Store};
use std::sync::Mutex;

pub use crate::mem::Vram;
pub use crate::qwen4::model::{Gdn, Mat, Moe, AH, BLOCKS, EXPERTS, GCONV, GDIM, H, HV, KX, MOE};
pub const VOCAB: usize = 248168;
/// Layers with an attention: 3, 7, .. 39. The others have the linear one.
pub const ATTN: usize = BLOCKS / 4;
/// Numbers of an attention's projection: queries with their gates, keys, values.
pub const PROJ: usize = AH * 512 + 2 * 512;

/// The projection's rows as the file has them: a matrix for each run of tensors in one format.
#[derive(Clone, Copy)]
pub struct Attn { pub proj: [Mat; 3], pub out: Mat, pub nq: Ptr, pub nk: Ptr }
pub enum Mixer { Gdn(Gdn), Attn(Attn) }
pub struct Block { pub norm: Ptr, pub mixer: Mixer, pub ffn_norm: Ptr, pub moe: Moe }
/// There is none for this model that the engine knows.
pub enum Draft {}

pub struct Model {
    pub blocks: Vec<Block>, pub norm: Ptr, pub head: Mat,
    pub rot: Ptr,             // rotations by 0..1023 positions, then by 0..1023 times 1024, 32 pairs of cos and sin each
    pub words: Ptr,           // the words in page-locked RAM as the GPU addresses them, see any_word in kernels/any.h
    pub store: Store,         // the experts in RAM, by block * EXPERTS + e
    classes: (Vec<u8>, Sizes),
    names: Vec<String>,       // of the experts' tensors, by block and part: for those that stay on the SSD
    pub source: Option<Gguf>, // the model file, if there are any
    later: Vec<Job>,          // what loads them
    pub kinds: Vec<u16>,      // any::kind of the experts, by block
    pub host: usize,          // bytes of RAM the rest takes
    pub eps: f32, pub ctx: usize, pub vram: usize, pub draft: Option<Draft>,
    _s: Stream,               // the one the weights were loaded with, see src/qwen4/model.rs
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

struct Plan { blocks: Vec<Block>, norm: Ptr, head: Mat, rot: Ptr }
const FOUR: (bool, bool, bool) = (true, false, false); // what the loader calls a file with experts that are neither NVFP4 nor i-quants

impl Model {
    /// What stays on the SSD besides experts: nothing.
    pub fn ssd_bytes(&self) -> usize { 0 }
    /// Whether the file can run: from the header alone.
    pub fn fits(g: &Gguf) -> Result<(), String> {
        if !super::known(g) { return Err("not a MiniCPM-o 5.5 file".into()); }
        for (k, want) in [("block_count", BLOCKS), ("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", KX), ("expert_feed_forward_length", 512), ("expert_shared_feed_forward_length", 512),
            ("attention.head_count", AH), ("attention.head_count_kv", 2), ("attention.key_length", 256), ("attention.value_length", 256), ("full_attention_interval", 4), ("rope.dimension_count", 64),
            ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", HV)] {
            let found = g.int(&format!("qwen35moe.{k}"));
            if found != Some(want as i64) { return Err(format!("qwen35moe.{k} is {found:?} here and {want} in MiniCPM-o 5.5")); }
        }
        match g.meta.get("qwen35moe.rope.freq_base") { Some(gguf::Value::Float(x)) if *x == 1e7 => {} x => return Err(format!("qwen35moe.rope.freq_base is {x:?}, not 1e7")) }
        // another model of the same build has another number of words
        let t = g.tensor("token_embd.weight")?;
        if t.dims != [H, VOCAB] { return Err(format!("token_embd.weight: expected {H} x {VOCAB}, found {:?}", t.dims)); }
        if !(any::ALL.contains(&t.ty) || matches!(t.ty, gguf::BF16 | gguf::F16)) { return Err(format!("token_embd.weight: type {} is not supported", t.ty)); }
        Self::plan(&mut Loader::new(g, true, FOUR, Sort::Any, true)).map(|_| ())
    }
    fn plan(l: &mut Loader) -> Result<Plan, String> {
        let mut blocks = vec![];
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            let mixer = if b % 4 == 3 {
                Mixer::Attn(Attn { proj: l.several(&[(n("attn_q"), AH * 512), (n("attn_k"), 512), (n("attn_v"), 512)], H)?, out: l.out(&n("attn_output"), AH * 256)?, nq: l.floats(&n("attn_q_norm"), 256)?, nk: l.floats(&n("attn_k_norm"), 256)? })
            } else {
                let [proj, ba, r0, r1] = l.several(&[(n("attn_qkv"), GCONV), (n("attn_gate"), HV * 128), (n("ssm_beta"), HV), (n("ssm_alpha"), HV)], H)?;
                Mixer::Gdn(Gdn { proj, ba, rest: [r0, r1], out: l.out(&n("ssm_out"), HV * 128)?, conv: l.floats(&n("ssm_conv1d"), 4 * GCONV)?, a: l.floats(&format!("blk.{b}.ssm_a"), HV)?, dt: l.floats(&format!("blk.{b}.ssm_dt.bias"), HV)?, norm: l.floats(&n("ssm_norm"), 128)? })
            };
            let (norm, ffn_norm, moe) = (l.floats(&n("attn_norm"), H)?, l.floats(&n("post_attention_norm"), H)?, l.moe(b)?);
            l.experts(b)?;
            blocks.push(Block { norm, mixer, ffn_norm, moe });
        }
        let [head] = l.several(&[("output.weight".into(), VOCAB)], H)?;
        let turn = |p: usize| (0..32).flat_map(move |i| { let a = p as f64 * 1e7f64.powf(-(i as f64) / 32.0); [a.cos() as f32, a.sin() as f32] });
        let rot: Vec<f32> = (0..1024).flat_map(turn).chain((0..1024).flat_map(|p| turn(p * 1024))).collect();
        Ok(Plan { blocks, norm: l.floats("output_norm.weight", H)?, head, rot: l.dev(&rot) })
    }
    pub fn load(g: &Gguf, threads: usize) -> Result<Model, String> {
        Self::fits(g)?;
        let mut l = Loader::new(g, true, FOUR, Sort::Any, false);
        let Plan { mut blocks, norm, mut head, rot } = Self::plan(&mut l)?;
        let words = g.tensor("token_embd.weight")?;
        let raw = matches!(words.ty, gguf::BF16 | gguf::F16); // as they are in the file
        for from in (0..VOCAB).step_by(4096) { let rows = 4096.min(VOCAB - from); l.jobs.push(if raw { Job::Table { name: "token_embd.weight", from, rows, to: 1 } } else { Job::Words { from, rows } }); }
        let (t, host) = (std::time::Instant::now(), (if raw { words.bytes_of(VOCAB * H) } else { kq::size(words.ty, VOCAB * H) }).next_multiple_of(4096));
        let (table, dev) = mem::gpu_host(host)?;
        assert!(dev % 4096 == 0);
        mem::told(host, 0, t);
        let (scales, later) = l.run(threads, table, std::ptr::null_mut())?;
        let fix = |m: &mut Mat| if m.half() { m.scale = scales[m.scale as usize]; };
        for b in &mut blocks {
            [&mut b.moe.router, &mut b.moe.s1, &mut b.moe.s2].into_iter().for_each(fix);
            match &mut b.mixer { Mixer::Gdn(g) => { [&mut g.proj, &mut g.ba, &mut g.out].into_iter().for_each(fix); g.rest.iter_mut().for_each(fix); } Mixer::Attn(a) => { a.proj.iter_mut().for_each(fix); fix(&mut a.out); } }
        }
        fix(&mut head);
        let kinds = std::mem::take(&mut l.kinds);
        let classes = Sizes::of(&kinds.iter().map(|&k| any::used(k as usize)).collect::<Vec<_>>());
        let eps = match g.meta.get("qwen35moe.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Model { blocks, norm, head, rot, words: dev + words.ty as Ptr, store: Store::none(), classes, names: vec![], source: None, later, kinds, host, eps, ctx: g.int("qwen35moe.context_length").unwrap_or(1 << 18) as usize, vram: l.v.total, draft: None, _s: l.s })
    }
    /// The stream the weights came with, for what else is loaded beside them.
    pub fn stream(&self) -> Stream { self._s }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, threads: usize, (sizes, places): (Sizes, usize), direct: Vec<Ptr>, skip: &[bool]) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        let class = (0..all).map(|e| self.class(e)).collect();
        let group = sizes.group() * if places < all { 1 } else { 8 };
        self.store = Store::sized(sizes, class, places, group, 3, direct, skip.contains(&true))?;
        mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        let mut jobs = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.names = vec![String::new(); MOE * 3];
            for j in &jobs { if let Job::Experts { name, b, which, .. } = j { self.names[b * 3 + which] = name.clone(); } }
        }
        // in small portions if RAM is short, and only what does not stay on the SSD
        if places < all {
            let n = if self.store.on_ssd { 1 } else { self.store.sizes.at_once(threads) };
            jobs = jobs.into_iter().flat_map(|j| match j {
                Job::Experts { name, b, e0, e1, which } => (e0..e1).step_by(n).filter(|e| !skip[b * EXPERTS + e]).map(|e| Job::Experts { name: name.clone(), b, e0: e, e1: (e + n).min(e1), which }).collect(),
                j => vec![j],
            }).collect();
        }
        run_all(g, jobs, threads, &self.store, [std::ptr::null_mut(); 2], 0, FOUR, &self.kinds, places < all).map(|_| ())
    }
    /// Loads part `which` of expert `id` into its place in RAM, by itself.
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        let j = Job::Experts { name: self.names[id / EXPERTS * 3 + which].clone(), b: id / EXPERTS, e0: id % EXPERTS, e1: id % EXPERTS + 1, which };
        run(g, &j, buf, std::ptr::null_mut(), s, &self.store, [0; 3], &Mutex::new(vec![]), FOUR, &self.kinds)
    }
    /// The kernels of Qwen4 for files in any format; those in kernels/minicpm.cpp come beside them, see `Near` in graph.rs.
    pub fn code(&self) -> &'static [u8] { hip::gpu().qwen4a() }
    pub fn all(&self) -> usize { MOE * EXPERTS }
    pub fn moe_blocks(&self) -> Vec<usize> { (0..BLOCKS).collect() }
    pub fn mark(&self) -> u32 { 0 }
    pub fn places(&self) -> Sizes { self.classes.1.clone() }
    /// Room for any expert.
    pub fn slot(&self) -> usize { self.classes.1.large() }
    pub fn class(&self, id: usize) -> u8 { self.classes.0[id / EXPERTS] }
    pub fn size(&self, id: usize) -> usize { any::used(self.kinds[id / EXPERTS] as usize) }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
    pub fn weights(&self, id: usize) -> maths::E { maths::E::new(self.expert(id), maths::ANY + self.kinds[id / EXPERTS] as usize) }
    pub fn pieces(&self, _: usize) -> usize { maths::PIECES }
    pub fn cost(&self) -> (f64, f64) { kq::COST }
    pub fn timed(&self) -> Option<(f64, f64)> { Some(kq::TIMED) }
    pub fn usual() -> Option<Vec<f32>> { None }
}
