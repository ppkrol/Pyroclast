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
/// The folders beside the model in which its helpers lie.
pub const HELPERS: [&str; 4] = ["vision", "audio", "tts", "token2wav-gguf"];
/// Whether a file is a part that the model sees, hears or speaks with, by its place and name: they have names of their own in the folders above, and
/// some put them beside the model. `path`: with the separators of this system or of a web address.
pub fn is_helper(path: &str) -> bool {
    let path = path.to_lowercase();
    let mut p = path.rsplit(['/', '\\']);
    let (name, dir) = (p.next().unwrap_or(""), p.next().unwrap_or(""));
    let own = name.contains("minicpm-o") && ["-vision-", "-audio-", "-tts-", "-projector-"].iter().any(|x| name.contains(x));
    name.ends_with(".gguf") && (own || dir == "token2wav-gguf" || matches!(name, "causal_hift.gguf" | "flow_extra.gguf" | "flow_matching.gguf"))
}
#[test] fn helpers_are_known_by_name_and_place() {
    for p in ["audio/MiniCPM-o-5_5-audio-F16.gguf", r"F:\m\vision\MiniCPM-o-5_5-vision-F16.gguf", "tts/MiniCPM-o-5_5-projector-F16.gguf", "MiniCPM-o-5_5-tts-F16.gguf", "x/token2wav-gguf/encoder.gguf", "flow_matching.gguf"] { assert!(is_helper(p), "{p}"); }
    for p in ["MiniCPM-o-5_5-Q4_K_M.gguf", "LCO-MiniCPM-o-5_5-Q8_0.gguf", "encoder.gguf", "audio/Llama-Q4_K.gguf", "tts/notes.txt", ""] { assert!(!is_helper(p), "{p}"); }
}
/// Whether a file is this model, by its header.
pub fn known(g: &crate::gguf::Gguf) -> bool { matches!(g.meta.get("general.architecture"), Some(crate::gguf::Value::Str(s)) if s == b"qwen35moe") }
