// MiniCPM-o 5.5: a mixture of experts built like Qwen3.5 35B-A3B. It runs on the engine of NemoChonk and Qwen4 (src/engine.rs). Its experts,
// its linear attention and all matrices have the sizes of Qwen4 35B-A3B, so nearly all their code is that of src/qwen4, on the processor and
// on the card (`qwen4a`, the kernels for any format). What it has not in common with Qwen4 is here and in kernels/minicpm.cpp: a plain
// residual stream, an attention that sees the whole chat, other gates in the linear one, no word table for the layers.
#![allow(dead_code)]
pub mod canvas;
pub mod chat;
pub mod decode;
pub mod duplex;
pub mod ears;
pub mod eyes;
pub mod model;
pub mod sound;
pub mod tools;
pub mod voice;
// what is the same as in Qwen4 35B-A3B
use crate::qwen4::maths;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
    include!("live.rs");
}
/// Whether a file is this model, by its header.
pub fn known(g: &crate::gguf::Gguf) -> bool { matches!(g.meta.get("general.architecture"), Some(crate::gguf::Value::Str(s)) if s == b"qwen35moe") }
